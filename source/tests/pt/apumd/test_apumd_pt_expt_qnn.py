# SPDX-License-Identifier: LGPL-3.0-or-later
"""PT-Expt APUMD stage transitions, quantization and checkpoint ownership."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import pytest
import torch

from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt_expt.apumd import (
    model,
)
from deepmd.pt_expt.apumd.entrypoints import (
    train,
)
from deepmd.pt_expt.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.pt_expt.utils.network import (
    FittingNet,
)

_REF = Path(__file__).resolve().parent / "ref"


def _input() -> dict:
    return {
        "apumd": {
            "version": 1,
            "max_nnei": 128,
            "fea_size": 32,
            "net_size": 128,
            "type_map": ["Ge", "Te"],
            "rcut": 7.0,
            "rcut_smth": 0.5,
            "qnn_numb_steps": 3,
        },
    }


def test_qnn_restores_tables_and_center_channels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the stored GeTe tables with real and virtual centers in one batch."""
    monkeypatch.chdir(tmp_path)
    Path("apumd").mkdir()
    cnn = train._normalized_input(_input(), "input.json", qnn=False, qnn_numb_steps=0)
    apumd_cfg.set_ntype(2)
    apumd_cfg.save("apumd/config.npy")
    for name in ("weight", "map"):
        shutil.copyfile(_REF / f"{name}_v1_cnn.npy", f"apumd/{name}.npy")
    qnn = train._normalized_input(cnn, "input.json", qnn=True, qnn_numb_steps=3)
    assert cnn["apumd"]["map_file"] == "none"
    for name in ("config", "weight", "map"):
        assert Path(qnn["apumd"][f"{name}_file"]) == Path("apumd") / f"{name}.npy"
    assert "s" in apumd_cfg.map and "descrpt_attr.t_std" in apumd_cfg.weight
    net = model.build_model(qnn["model"])
    desc = next(m for m in net.modules() if isinstance(m, DescrptDPA1))
    fit = next(m for m in net.modules() if isinstance(m, FittingNet))
    assert not any(p.requires_grad for p in desc.parameters())
    coord = torch.tensor(
        [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, -1]])
    nlist = torch.full((1, 3, 128), -1, dtype=torch.int64)
    nlist[0, :2, 0] = torch.tensor([1, 0])
    features = desc.call(coord, atype, nlist)[0]
    assert features.shape == (1, 3, fit.layers[0].w.shape[0])
    assert torch.count_nonzero(features[0, -1]) == 0
    expected = fit.call_last(fit.call_until_last(features))
    expected[:, :2].sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in fit.parameters()
    )
    assert torch.count_nonzero(fit.layers[0].w.grad)
    # Re-initializing another APUMD model must not change this one.
    apumd_cfg.map.clear()
    apumd_cfg.dscp.clear()
    apumd_cfg.nbit.clear()
    apumd_cfg.enable = False
    torch.testing.assert_close(desc.call(coord, atype, nlist)[0], features)
    torch.testing.assert_close(fit(features), expected)


@pytest.mark.parametrize("nf", [0, 1])
def test_fitting_rounds_type_and_frame_separately(nf: int) -> None:
    """Match the device arithmetic and preserve parameters and CNN behavior."""
    from deepmd.pt.apumd.utils.network import (
        matmul_fitnet_apumd,
        quantize_apumd,
        tanh4_flt_apumd,
    )

    apumd_cfg.enable = True
    apumd_cfg.quantize_fitting_net = True
    apumd_cfg.version = 1
    apumd_cfg.fitn["NTAVC"] = 2
    apumd_cfg.numb_fparam = nf
    apumd_cfg.nbit.update(NBIT_FIT_DATA_FL=12, NBIT_FIT_SHORT_FL=8)
    net = FittingNet(
        5 + nf, 1, neuron=[4], activation_function="tanh4", seed=21, precision="float64"
    )
    dense = copy.deepcopy(net)
    params = list(net.parameters())
    model.install_apumd_hooks(net)
    assert all(a is b for a, b in zip(params, net.parameters(), strict=True))
    net.load_state_dict(dense.state_dict())
    x = torch.linspace(-0.7, 0.9, (5 + nf) * 2, dtype=torch.float64).reshape(2, -1)
    x.requires_grad_(True)

    def rounded(tensor: torch.Tensor) -> torch.Tensor:
        return quantize_apumd(tensor, 1, 12, 12, -1)

    first, last = net.layers
    main = matmul_fitnet_apumd(rounded(x[:, :3]), rounded(first.w[:3]), 12, 8, 1)
    h = rounded(main) + rounded(x[:, 3:5] @ first.w[3:5])
    if nf:
        h = h + rounded(x[:, 5:] @ first.w[5:])
    h = rounded(tanh4_flt_apumd(rounded(h + rounded(first.b))))
    y = matmul_fitnet_apumd(rounded(h), rounded(last.w), 12, 8, 0)
    expected = rounded(rounded(y) + rounded(last.b))
    actual = net(x)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not torch.equal(dense(x), actual)
    actual.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad)
    torch.testing.assert_close(copy.deepcopy(net)(x), actual)


def test_qnn_stage_schedule_and_neighbor_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the CNN minimum distance and run step zero as a separate pass."""
    from deepmd.pt.apumd.entrypoints import (
        mapt,
        wrap,
    )
    from deepmd.pt.apumd.utils.fio import (
        FioDic,
    )
    from deepmd.pt_expt.entrypoints import (
        main,
    )
    from deepmd.pt_expt.model.get_model import (
        get_model,
    )

    monkeypatch.chdir(tmp_path)
    user = _input()
    user["apumd"].update(
        qnn_use_step0=True, qnn_step0_lr=1e-10, qnn_start_lr=2e-4, qnn_stop_lr=1e-6
    )
    Path("input.json").write_text(json.dumps(user), encoding="utf8")
    calls = []
    packages = []
    original_load = torch.load

    def load(*args: Any, **kwargs: Any) -> Any:
        assert kwargs["weights_only"] is True
        return original_load(*args, **kwargs)

    def run(self: Any, options: Any) -> None:
        config = FioDic().load(options.input_file, {})
        self.dump_config(config, options.output)
        calls.append((options.init_model, config))
        self.run_training(config, options, None if options.skip_neighbor_stat else 2.25)

    class Trainer:
        def __init__(self, config: dict, *args: Any, **kwargs: Any) -> None:
            self.model = get_model(copy.deepcopy(config["model"]))
            self.prefix = config["training"]["save_ckpt"]

        def run(self) -> None:
            torch.save({"model": self.model.state_dict()}, f"{self.prefix}-1.pt")

    def make_table(*, apumd_config: str, apumd_weight: str, apumd_map: str) -> None:
        assert Path(apumd_weight).is_file()
        assert FioDic().load(apumd_config, {})["dscp"]["dmin"] == pytest.approx(2.25)
        shutil.copyfile(_REF / "map_v1_cnn.npy", apumd_map)

    def package(**paths: str) -> None:
        packages.append(Path(paths["apumd_weight"]).name)
        Path(paths["apumd_model"]).write_bytes(b"pack")

    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(main.PTExptTrainEntrypoint, "run", run)
    monkeypatch.setattr(main, "get_trainer", Trainer)
    monkeypatch.setattr(mapt, "mapt", make_table)
    monkeypatch.setattr(wrap, "wrap", package)
    train.train_apumd(INPUT="input.json")
    assert packages == ["weight.npy", "weight_qnn.npy"]
    assert len(calls) == 3
    (_, cnn), (ckpt0, step0), (ckpt, qnn) = calls
    assert ckpt0 == ckpt == cnn["training"]["save_ckpt"] + "-1.pt"
    assert step0["training"]["numb_steps"] == 1
    assert step0["training"]["save_ckpt"] != qnn["training"]["save_ckpt"]
    assert step0["learning_rate"]["start_lr"] == 1e-10
    assert qnn["training"]["numb_steps"] == 3
    assert qnn["learning_rate"]["start_lr"] == 2e-4
    assert qnn["learning_rate"]["stop_lr"] == 1e-6


def test_worker_observes_primary_result_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker waits for the chief without ever writing an artifact."""
    rank = 0
    mailbox = []
    writes = []

    def broadcast(message: list[Any], src: int) -> None:
        if rank == src:
            mailbox[:] = message
        else:
            message[:] = mailbox

    monkeypatch.setattr(train.dist, "is_available", lambda: True)
    monkeypatch.setattr(train.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(train.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(train.dist, "broadcast_object_list", broadcast)
    for rank in (0, 1):
        train._on_primary(writes.append, rank)
    assert writes == [0]
    for rank in (0, 1):
        with pytest.raises(RuntimeError, match="no checkpoint"):
            train._on_primary(train._require_ckpt, "missing-apumd-qnn")


def test_cpu_session_owns_only_the_group_it_creates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU-only builds must never request NCCL or tear down an external group."""
    from deepmd.pt_expt.utils import (
        env,
    )

    events = []
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(train.dist, "is_available", lambda: True)
    monkeypatch.setattr(train.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(train.dist, "is_gloo_available", lambda: True)
    monkeypatch.setattr(
        train.dist, "init_process_group", lambda backend: events.append(backend)
    )
    monkeypatch.setattr(
        train.dist, "destroy_process_group", lambda: events.append("destroy")
    )

    def broken_session() -> None:
        with train._training_session("input.json", {}):
            raise ValueError("training failed")

    with pytest.raises(ValueError, match="training failed"):
        broken_session()
    assert events == ["gloo", "destroy"]
    monkeypatch.setattr(train.dist, "is_gloo_available", lambda: False)
    with (
        pytest.raises(RuntimeError, match="requires Gloo"),
        train._training_session("input.json", {}),
    ):
        pytest.fail("Missing Gloo should abort before training.")
    monkeypatch.setattr(train.dist, "is_initialized", lambda: True)
    with train._training_session("input.json", {}):
        assert events == ["gloo", "destroy"]
    assert events == ["gloo", "destroy"]
