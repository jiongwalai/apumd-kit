# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise CNN export through the APUMD stage dispatcher."""

import json
from pathlib import (
    Path,
)

import pytest
import torch.distributed as dist

from deepmd.pt.apumd.entrypoints import (
    train as pt,
)
from deepmd.pt.entrypoints import (
    main as pt_main,
)


@pytest.fixture
def cnn(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    ref = Path(__file__).parent / "ref" / "train_cnn_v1.json"
    user = json.loads(ref.read_text(encoding="utf-8"))

    def run(step="s1", export="pt", qnn_steps=0):
        user["apumd"]["qnn_numb_steps"] = qnn_steps
        Path("input.json").write_text(json.dumps(user), encoding="utf-8")
        pt.train_apumd(
            INPUT="input.json", step=step, export=export, init_model=None, restart=None
        )

    monkeypatch.setattr(pt, "pt_train", lambda **kwargs: None)
    monkeypatch.setattr(pt, "_selected_checkpoint", lambda *_: ("cnn.pt", 1, "live"))
    monkeypatch.setattr(pt, "_save_weight_from_ckpt", lambda *_: True)
    monkeypatch.setattr(pt, "_update_config_from_weights", lambda *_: None)
    return run


def _fail_freeze(**kwargs):
    raise ValueError("TorchScript failed")


@pytest.mark.parametrize(("step", "qnn_steps"), [("s1", 2), ("all", 0)])
def test_required_cnn_freeze_propagates_failure(cnn, monkeypatch, step, qnn_steps):
    monkeypatch.setattr(pt_main, "freeze", _fail_freeze)
    with pytest.raises(ValueError, match="TorchScript failed"):
        cnn(step=step, qnn_steps=qnn_steps)


def test_required_cnn_freeze_needs_checkpoint(cnn, monkeypatch):
    monkeypatch.setattr(pt, "_selected_checkpoint", lambda *_: (None, 0, "live"))
    with pytest.raises(FileNotFoundError, match="CNN checkpoint"):
        cnn()


def test_software_export_writes_cnn_model(cnn, monkeypatch):
    def freeze(*, model, output):
        assert model == "cnn.pt"
        Path(output).write_bytes(b"frozen")

    monkeypatch.setattr(pt_main, "freeze", freeze)
    cnn()
    assert Path("apumd/frozen_model.pth").read_bytes() == b"frozen"


@pytest.mark.parametrize(("export", "failure"), [("pt", "mapt"), ("all", "wrap")])
def test_workers_receive_cnn_export_error_before_qnn(cnn, monkeypatch, export, failure):
    mailbox = []
    attempts = []

    def broadcast(message, src):
        if rank == src:
            mailbox[:] = message
        else:
            message[:] = mailbox

    def fail(**kwargs):
        attempts.append(rank)
        raise OSError(f"{failure} failed")

    # The CNN freeze is optional when QNN will produce the final model.
    monkeypatch.setattr(pt_main, "freeze", _fail_freeze)
    monkeypatch.setattr(pt, "mapt", lambda **kwargs: None)
    monkeypatch.setattr(pt, failure, fail)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)
    for rank in (0, 1):
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        monkeypatch.setenv("RANK", str(rank))
        with pytest.raises(RuntimeError, match=f"OSError: {failure} failed"):
            cnn(step="all", export=export, qnn_steps=2)
    assert attempts == [0]
    assert not Path("apumd/train_qnn.json").exists()
