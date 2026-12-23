# SPDX-License-Identifier: LGPL-3.0-or-later
"""End-to-end APUMD PT pipeline smoke.

Runs the real ``dp --pt train-apumd`` code path in a scratch directory --
CNN train -> freeze -> weight export -> mapt -> wrap -- and checks that the
device package and its inputs exist. Requires PyTorch and the compiled operators.
"""

from __future__ import annotations

import json
import zipfile
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from deepmd.pt.apumd.entrypoints.train import (
    _save_weight_from_ckpt,
    normalized_input,
    normalized_input_qnn,
    train_apumd,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.utils.finetune import (
    get_finetune_rules,
)
from deepmd.pt.utils.finetune_state import (
    attach_finetune_state,
)
from deepmd.utils.argcheck import (
    normalize,
)
from deepmd.utils.compat import (
    update_deepmd_input,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
DATA = REPO_ROOT / "examples" / "nvnmd" / "data"
BASE_INPUT = Path(__file__).parent / "ref" / "train_cnn_v1.json"
STEPS = 4

ARTIFACTS = ("config.npy", "weight.npy", "map.npy", "model.pb")


def _smoke_input(numb_steps: int = STEPS) -> dict:
    """The shipped v1 input, shortened to a few steps and pointed at the data."""
    jdata = json.loads(BASE_INPUT.read_text(encoding="utf-8"))
    jdata["learning_rate"]["decay_steps"] = numb_steps
    training = jdata["training"]
    training.pop("stop_batch", None)
    training.update(
        {
            "numb_steps": numb_steps,
            "disp_freq": numb_steps,
            "save_freq": numb_steps,
            "numb_test": 1,
            "training_data": {"systems": [str(DATA)], "batch_size": [1]},
        }
    )
    return jdata


def test_train_apumd_pipeline_writes_the_four_artifacts(tmp_path, monkeypatch):
    """One ``train-apumd`` run must produce config/weight/map/model.pb."""
    monkeypatch.chdir(tmp_path)
    input_json = tmp_path / "input.json"
    input_json.write_text(json.dumps(_smoke_input(), indent=2), encoding="utf-8")

    train_apumd(INPUT=str(input_json), init_model=None, restart=None, step="all")

    out = tmp_path / "apumd"
    for name in ARTIFACTS:
        path = out / name
        assert path.is_file(), f"train-apumd did not write apumd/{name}"
        assert path.stat().st_size > 0, f"apumd/{name} is empty"

    # A zero-step QNN (the default) must not fabricate a QNN config.
    assert not (out / "config_qnn.npy").exists()

    config = np.load(out / "config.npy", allow_pickle=True)[0]
    assert int(config["ctrl"]["VERSION"]) == 1
    assert int(config["ctrl"]["MAX_NNEI"]) == int(_smoke_input()["apumd"]["max_nnei"])
    # dmin is resolved from the data/weight statistic, never left at the 0 default
    # of an unresolved config.
    assert float(config["dscp"]["dmin"]) > 0.0

    mapt = np.load(out / "map.npy", allow_pickle=True)[0]
    for key in ("s", "h", "g", "k", "gt", "cfg_u2s", "cfg_s2g"):
        assert key in mapt, f"mapping table is missing {key}"


def test_train_apumd_s1_stage_only(tmp_path, monkeypatch):
    """``--step s1`` is the documented export path and needs no QNN steps."""
    monkeypatch.chdir(tmp_path)
    input_json = tmp_path / "input.json"
    input_json.write_text(json.dumps(_smoke_input(2), indent=2), encoding="utf-8")

    train_apumd(INPUT=str(input_json), init_model=None, restart=None, step="s1")

    out = tmp_path / "apumd"
    for name in ARTIFACTS:
        assert (out / name).is_file(), f"step=s1 did not write apumd/{name}"


def _trainer_input() -> dict:
    """Persist the derived configuration as the train-apumd entry point does."""
    Path("input.json").write_text(json.dumps(_smoke_input(2)), encoding="utf-8")
    config = normalized_input("input.json", ".", "config.npy")
    apumd_cfg.save("config.npy")
    return config


def test_zbl_export_keeps_pt_neighbor_distance(tmp_path, monkeypatch):
    """Rewriting composite keys must keep the outer model's distance buffer."""
    monkeypatch.chdir(tmp_path)
    config = normalize(update_deepmd_input(_trainer_input(), warning=False))
    trainer = get_trainer(deepcopy(config))
    state = {
        key.replace("atomic_model.", "atomic_model.models.0."): value
        for key, value in trainer.wrapper.state_dict().items()
    }
    key = "model.Default.min_nbor_dist"
    state[key] = torch.full_like(state[key], 1.25)
    torch.save({"model": state}, "zbl.pt")
    Path("model.json").write_text(json.dumps(config), encoding="utf-8")
    assert _save_weight_from_ckpt("model.json", "zbl.pt", "weight.npy")
    weight = np.load("weight.npy", allow_pickle=True)[0]
    assert weight["train_attr.min_nbor_dist"] == 1.25


def test_skip_neighbor_stat_reaches_cnn_trainer(tmp_path, monkeypatch):
    """Stop at the trainer boundary so this option needs no model or data scan."""
    monkeypatch.chdir(tmp_path)
    Path("input.json").write_text(json.dumps(_smoke_input(2)), encoding="utf-8")

    class ReachedTrainer(Exception):
        pass

    def check_skip(**kwargs):
        assert kwargs["skip_neighbor_stat"] is True
        raise ReachedTrainer

    monkeypatch.setattr("deepmd.pt.apumd.entrypoints.train.pt_train", check_skip)
    with pytest.raises(ReachedTrainer):
        train_apumd(
            INPUT="input.json",
            init_model=None,
            restart=None,
            step="s1",
            skip_neighbor_stat=True,
        )


@pytest.mark.parametrize("zbl", [False, True])
def test_qnn_restart_preserves_trained_weights_and_bias(tmp_path, monkeypatch, zbl):
    """A restart must pair the optimizer moments with the trained QNN weights."""
    monkeypatch.chdir(tmp_path)
    config = _trainer_input()
    if zbl:
        # One radius column and three short-range pair channels for two types.
        table = tmp_path / "pair.txt"
        radius = np.linspace(0.0, 6.0, 61)
        pair = np.exp(-radius)
        np.savetxt(table, np.column_stack((radius, pair, pair, pair)))
        config["model"].update(use_srtab=str(table), sw_rmin=0.8, sw_rmax=1.0)
    weights = np.load(BASE_INPUT.with_name("weight_v1_cnn.npy"), allow_pickle=True)[0]
    weights["final_layer.bias"] = np.array([0.25])
    weights["t_bias_atom_e"] = np.array([1.0, 2.0])
    np.save("weight.npy", [weights])
    config = normalized_input_qnn(
        config,
        ".",
        "config.npy",
        "weight.npy",
        str(BASE_INPUT.with_name("map_v1_cnn.npy")),
        qnn_policy={"qnn_numb_steps": 2},
    )
    config = normalize(update_deepmd_input(config, warning=False))
    trainer = get_trainer(deepcopy(config))
    atomic = trainer.model.atomic_model
    fitting = (atomic.models[0] if zbl else atomic).fitting_net
    bias = fitting.filter_layers.networks[0].layers[-1].bias
    torch.testing.assert_close(bias, torch.full_like(bias, 0.25))
    torch.testing.assert_close(
        fitting.bias_atom_e, torch.zeros_like(fitting.bias_atom_e)
    )
    energy_bias = trainer.model.get_out_bias()[0, :, 0]
    np.testing.assert_array_equal(energy_bias.cpu().numpy(), [1, 2])

    # Take one deterministic optimizer step, then save a distinct atom bias.
    bias.grad = torch.ones_like(bias)
    trainer.optimizer.step()
    assert bias.item() != 0.25
    fitting.bias_atom_e.add_(3)
    energy_bias.add_(4)
    trainer._save_training_checkpoint(step=0, display_step=1, lr=1e-3)
    saved = torch.load(trainer.latest_model, map_location="cpu", weights_only=True)
    assert saved["model"]["_extra_state"]["train_infos"]["step"] == 1
    # Exercise both the old zero-based PT record and an explicit count.
    trainer.wrapper.train_infos["step"] = 0 if zbl else 1
    torch.save(
        {
            "model": trainer.wrapper.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
        },
        "qnn.pt",
    )

    resumed = get_trainer(deepcopy(config), restart_model="qnn.pt")
    assert resumed.start_step == 1
    atomic = resumed.model.atomic_model
    learned = atomic.models[0] if zbl else atomic
    restored = learned.fitting_net
    restored_bias = restored.filter_layers.networks[0].layers[-1].bias
    torch.testing.assert_close(restored_bias, bias, atol=0, rtol=0)
    torch.testing.assert_close(
        restored.bias_atom_e, fitting.bias_atom_e, atol=0, rtol=0
    )
    torch.testing.assert_close(resumed.model.get_out_bias()[0, :, 0], energy_bias)
    torch.testing.assert_close(
        resumed.optimizer.state[restored_bias], trainer.optimizer.state[bias]
    )
    assert all(p.requires_grad for p in restored.parameters())
    assert not any(p.requires_grad for p in learned.descriptor.parameters())


def test_direct_trainer_persists_effective_apumd_model(tmp_path, monkeypatch):
    """A checkpoint must rebuild without access to the training configuration."""
    monkeypatch.chdir(tmp_path)
    config = normalize(update_deepmd_input(_trainer_input(), warning=False))
    descriptor = config["model"]["descriptor"]
    descriptor.pop("apumd_enable")
    descriptor.pop("apumd_two_side_strip")
    config["model"]["fitting_net"]["activation_function"] = "tanh"
    trainer = get_trainer(config)
    params = trainer.wrapper.state_dict()["_extra_state"]["model_params"]
    assert params["descriptor"]["apumd_enable"]
    assert params["descriptor"]["apumd_two_side_strip"]
    assert params["fitting_net"]["activation_function"] == "tanh4"
    apumd_cfg.enable = False
    rebuilt = get_model(params)
    rebuilt.load_state_dict(trainer.model.state_dict())


@pytest.mark.parametrize("checkpoint", ["concat.pt", "concat.pt2"])
def test_force_finetune_loads_concat_before_migrating_strip(
    tmp_path, monkeypatch, checkpoint
):
    """Target-only strip parameters must never be loaded into the concat model."""
    monkeypatch.chdir(tmp_path)
    config = normalize(update_deepmd_input(_trainer_input(), warning=False))
    source = deepcopy(config)
    source.pop("apumd")
    source["model"]["descriptor"].update(
        tebd_input_mode="concat", apumd_enable=False, apumd_two_side_strip=False
    )
    original = get_trainer(source)
    concat = original.model.get_descriptor().se_atten.filter_layers.networks[0]
    torch.save({"model": original.wrapper.state_dict()}, "concat.pt")
    if checkpoint.endswith(".pt2"):
        # Trainer must read both model metadata and weights from the attachment.
        with zipfile.ZipFile(checkpoint, "w") as archive:
            archive.writestr("network/data/aotinductor/model/model.so", b"unused")
        attach_finetune_state("concat.pt", checkpoint)
    _, links = get_finetune_rules(
        checkpoint, config["model"], change_model_params=False
    )
    trainer = get_trainer(
        config, finetune_model=checkpoint, finetune_links=links, force_load=True
    )
    block = trainer.model.get_descriptor().se_atten
    radial = block.filter_layers.networks[0].layers[0].matrix
    strip = block.filter_layers_strip.networks[0].layers[0].matrix
    weights = concat.layers[0].matrix
    torch.testing.assert_close(radial, weights[:1])
    torch.testing.assert_close(strip[: len(weights) - 1], weights[1:])
    assert torch.count_nonzero(strip[len(weights) - 1 :]) == 0


def test_train_apumd_export_pt_stops_before_the_device_package(tmp_path, monkeypatch):
    """``--export pt`` keeps the software artifacts and skips mapt/wrap.

    Full-periodic-table pretraining (ntype beyond the device ntype_max) uses
    this path: the checkpoint, frozen graph and weight.npy are the deliverable.
    """
    monkeypatch.chdir(tmp_path)
    input_json = tmp_path / "input.json"
    input_json.write_text(json.dumps(_smoke_input(2), indent=2), encoding="utf-8")

    train_apumd(
        INPUT=str(input_json), init_model=None, restart=None, step="s1", export="pt"
    )

    out = tmp_path / "apumd"
    assert (out / "frozen_model.pth").stat().st_size > 0
    for name in ("config.npy", "weight.npy"):
        assert (out / name).is_file(), f"--export pt did not write apumd/{name}"
    assert not (out / "map.npy").exists(), "--export pt must not run mapt"
    assert not (out / "model.pb").exists(), "--export pt must not run wrap"


def test_train_apumd_export_pt_runs_qnn_with_cnn_tables(tmp_path, monkeypatch):
    """Software-only QNN training still needs the CNN mapping tables."""
    monkeypatch.chdir(tmp_path)
    config = _smoke_input(2)
    config["apumd"]["qnn_numb_steps"] = 2
    Path("input.json").write_text(json.dumps(config), encoding="utf-8")
    train_apumd(
        INPUT="input.json", init_model=None, restart=None, step="all", export="pt"
    )

    out = tmp_path / "apumd"
    assert (out / "map.npy").stat().st_size > 0
    assert (out / "frozen_model_qnn.pth").stat().st_size > 0
    software = json.loads((out / "frozen_model_qnn.pth.json").read_text())
    assert software["training_stage"] == "qnn"
    assert software["execution"] == "dense" and software["quantized"] is False
    assert not (out / "model.pb").exists()
    cnn = np.load(out / "weight.npy", allow_pickle=True)[0]
    qnn = np.load(out / "weight_qnn.npy", allow_pickle=True)[0]
    assert not np.array_equal(cnn["layer_1.matrix"], qnn["layer_1.matrix"])
    checkpoint = torch.load(
        out / "model_qnn.ckpt-2.pt", map_location="cpu", weights_only=True
    )
    state = checkpoint["model"]
    for key, value in state.items():
        if torch.is_tensor(value):
            assert torch.isfinite(value).all(), key
    bias = state["model.Default.atomic_model.out_bias"][0, :, 0]
    fitting_bias = state["model.Default.atomic_model.fitting_net.bias_atom_e"]
    np.testing.assert_allclose(bias.numpy(), cnn["t_bias_atom_e"])
    assert torch.count_nonzero(fitting_bias) == 0
