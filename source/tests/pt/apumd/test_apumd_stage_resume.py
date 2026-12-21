# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the state handed from APUMD stages to the backend trainers."""

import json
import shutil
from contextlib import (
    nullcontext,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch
import torch.distributed as dist

from deepmd.pt.apumd.entrypoints import (
    train as pt,
)
from deepmd.pt.entrypoints import (
    main as pt_main,
)
from deepmd.pt_expt.apumd.entrypoints import (
    train as pt_expt,
)

_REF = Path(__file__).resolve().parent / "ref"


class _ReachedTrainer(Exception):
    """Stop after capturing the final pass, before it writes a checkpoint."""


@pytest.fixture
def stages(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    root = Path("apumd")
    root.mkdir()
    user = json.loads((_REF / "train_cnn_v1.json").read_text(encoding="utf-8"))
    user["apumd"].update(qnn_numb_steps=3, qnn_use_step0=True, rcut=7.0)
    user["validating"] = {"full_validation": True, "save_best": True}
    Path("input.json").write_text(json.dumps(user), encoding="utf-8")
    for name in ("config", "map", "weight"):
        shutil.copyfile(_REF / f"{name}_v1_cnn.npy", root / f"{name}.npy")
    return root


def test_cnn_forwards_frozen_initial_model(stages, monkeypatch):
    def check(**kwargs):
        assert kwargs["init_frz_model"] == "seed.pth"
        assert kwargs["init_model"] is None and kwargs["restart"] is None
        raise _ReachedTrainer

    monkeypatch.setattr(pt, "pt_train", check)
    with pytest.raises(_ReachedTrainer):
        pt.train_apumd(
            INPUT="input.json",
            step="s1",
            init_model=None,
            restart=None,
            init_frz_model="seed.pth",
        )


@pytest.mark.parametrize("backend", [pt, pt_expt])
def test_s2_restart_skips_cnn_and_step_zero(stages, monkeypatch, backend):
    def check(**kwargs):
        assert Path(kwargs["input_file"]) == stages / "train_qnn.json"
        assert kwargs["restart"] == "resume-qnn.pt"
        assert kwargs["init_model"] is None
        assert not (stages / "train_qnn_step0.json").exists()
        raise _ReachedTrainer

    def unexpected_cnn(*args):
        pytest.fail("A QNN restart must not consult a CNN checkpoint")

    monkeypatch.setattr(pt, "_selected_checkpoint", unexpected_cnn)
    monkeypatch.setattr(pt_expt, "_require_ckpt", unexpected_cnn)
    monkeypatch.setattr(pt_expt, "_training_session", lambda *args: nullcontext())
    monkeypatch.setattr(pt, "pt_train", check)
    monkeypatch.setattr(pt_expt, "_run_pt_expt_training", check)
    with pytest.raises(_ReachedTrainer):
        backend.train_apumd(
            INPUT="input.json", step="s2", init_model=None, restart="resume-qnn.pt"
        )


def test_qnn_initializes_both_passes_from_cnn_after_remapping(stages, monkeypatch):
    checkpoint = "apumd/model.ckpt-3.pt"
    checked = []
    calls = []

    def regenerate(*, apumd_config, apumd_weight, apumd_map):
        assert Path(apumd_config) == stages / "config_qnn.npy"
        assert np.load(apumd_config, allow_pickle=True)[0]["dscp"]["dmin"] == 1.75
        assert Path(apumd_map) == stages / "map_qnn.npy"
        assert not (stages / "train_qnn.json").exists()
        assert not (stages / "train_qnn_step0.json").exists()
        shutil.copyfile(stages / "map.npy", apumd_map)

    def check(**kwargs):
        assert kwargs["init_model"] == checkpoint
        assert kwargs["restart"] is None
        config = json.loads(Path(kwargs["input_file"]).read_text(encoding="utf-8"))
        apumd = config["apumd"]
        assert Path(apumd["config_file"]) == stages / "config_qnn.npy"
        assert Path(apumd["map_file"]) == stages / "map_qnn.npy"
        assert Path(apumd["map_file"]).is_file()
        assert apumd["quantize_descriptor"] and apumd["quantize_fitting_net"]
        calls.append(config["training"]["numb_steps"])
        if len(calls) == 2:
            raise _ReachedTrainer

    monkeypatch.setattr(
        pt, "_selected_checkpoint", lambda *args: (checkpoint, 3, "live")
    )
    monkeypatch.setattr(
        pt, "_check_init_model_compat", lambda model, ckpt: checked.append(ckpt)
    )
    monkeypatch.setattr(pt, "_aligned_dmin", lambda *args: (1.75, "weights"))
    monkeypatch.setattr(pt, "mapt", regenerate)
    monkeypatch.setattr(pt, "pt_train", check)
    with pytest.raises(_ReachedTrainer):
        pt.train_apumd(INPUT="input.json", step="s2", init_model=None, restart=None)
    assert calls == [1, 3]
    assert checked == [checkpoint]


def test_pt_expt_retains_validation_in_both_stages(stages):
    user = json.loads(Path("input.json").read_text(encoding="utf-8"))
    cnn = pt_expt._normalized_input(user, "input.json", qnn=False, qnn_numb_steps=3)
    qnn = pt_expt._normalized_input(cnn, "input.json", qnn=True, qnn_numb_steps=3)
    assert cnn["validating"] == qnn["validating"] == user["validating"]
    assert cnn["validating"] is not user["validating"]
    assert qnn["validating"] is not cnn["validating"]


def test_pt_qnn_uses_cnn_frame_statistics_and_freezes_descriptor(stages, monkeypatch):
    """A fresh QNN keeps the checkpoint statistics, with a new optimizer."""
    from deepmd.pt.entrypoints.main import (
        get_trainer,
    )
    from deepmd.utils.argcheck import (
        normalize,
    )
    from deepmd.utils.compat import (
        update_deepmd_input,
    )

    data = _REF.parents[4] / "examples" / "nvnmd" / "data"
    shutil.copytree(data, "data")
    frames = np.load("data/set.000/coord.npy").shape[0]
    np.save("data/set.000/fparam.npy", np.arange(frames, dtype=np.float64)[:, None])
    user = json.loads(Path("input.json").read_text(encoding="utf-8"))
    user.pop("validating")
    user["apumd"].update(numb_fparam=1, qnn_use_step0=False)
    user["training"]["training_data"] = {"systems": ["data"], "batch_size": [1]}
    Path("input.json").write_text(json.dumps(user), encoding="utf-8")
    config = pt.normalized_input("input.json", "apumd", "apumd/config.npy")
    pt.apumd_cfg.save("apumd/config.npy")
    cnn = get_trainer(normalize(update_deepmd_input(config, warning=False)))
    fitting = cnn.model.atomic_model.fitting_net
    fitting.fparam_avg.fill_(123.25)
    fitting.fparam_inv_std.fill_(0.125)
    cnn.wrapper.train_infos["step"] = 3
    checkpoint = stages / "model.ckpt-3.pt"
    torch.save({"model": cnn.wrapper.state_dict()}, checkpoint)

    def check(**kwargs):
        assert Path(kwargs["init_model"]) == checkpoint
        qnn = json.loads(Path(kwargs["input_file"]).read_text(encoding="utf-8"))
        trainer = get_trainer(
            normalize(update_deepmd_input(qnn, warning=False)),
            init_model=kwargs["init_model"],
        )
        assert trainer.start_step == 0
        atomic = trainer.model.atomic_model
        assert atomic.fitting_net.fparam_avg.item() == 123.25
        assert atomic.fitting_net.fparam_inv_std.item() == 0.125
        assert not any(p.requires_grad for p in atomic.descriptor.parameters())
        assert all(p.requires_grad for p in atomic.fitting_net.parameters())
        raise _ReachedTrainer

    monkeypatch.setattr(pt, "pt_train", check)
    with pytest.raises(_ReachedTrainer):
        pt.train_apumd(INPUT="input.json", step="s2", init_model=None, restart=None)


@pytest.mark.parametrize(
    ("device", "backend"), [("cpu", "gloo"), ("cuda:0", "cuda:nccl,cpu:gloo")]
)
def test_pt_distributed_backend_across_stages(monkeypatch, device, backend):
    lifecycle = []
    monkeypatch.setattr(pt_main, "DEVICE", torch.device(device))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(
        dist, "is_initialized", lambda: bool(lifecycle) and lifecycle[-1] != "destroy"
    )
    monkeypatch.setattr(
        dist, "init_process_group", lambda backend: lifecycle.append(backend)
    )
    monkeypatch.setattr(
        dist, "destroy_process_group", lambda: lifecycle.append("destroy")
    )
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    pt_main._init_training_process_group()
    assert lifecycle == []
    monkeypatch.setenv("LOCAL_RANK", "0")
    pt_main._init_training_process_group()
    pt._reinit_distributed()
    # The trainer must reuse the group the fine-tuning phase just created.
    pt_main._init_training_process_group()
    assert lifecycle == [backend, "destroy", backend]


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("failure", [True, False])
def test_qnn_publication_shares_result_and_preserves_group(
    monkeypatch, existing, failure
):
    monkeypatch.setenv("LOCAL_RANK", "0")
    lifecycle = []
    mailbox = []
    rank = 0

    def broadcast(message, src):
        if rank == src:
            mailbox[:] = message
        else:
            message[:] = mailbox

    def prepare():
        assert rank == 0
        if failure:
            raise ValueError("map generation failed")
        return "cnn.pt", "map_qnn.npy"

    monkeypatch.setattr(dist, "is_initialized", lambda: existing)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(
        dist, "init_process_group", lambda backend: lifecycle.append(backend)
    )
    monkeypatch.setattr(
        dist, "destroy_process_group", lambda: lifecycle.append("destroy")
    )
    for rank in (0, 1):
        if failure:
            with pytest.raises(RuntimeError, match="map generation failed"):
                pt._prepare_qnn_on_primary(prepare)
        else:
            assert pt._prepare_qnn_on_primary(prepare) == ("cnn.pt", "map_qnn.npy")
    assert lifecycle == ([] if existing else ["gloo", "destroy"] * 2)
