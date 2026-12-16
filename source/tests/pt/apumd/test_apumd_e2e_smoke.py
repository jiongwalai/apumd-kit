# SPDX-License-Identifier: LGPL-3.0-or-later
"""End-to-end APUMD PT pipeline smoke.

Runs the real ``dp --pt train-apumd`` code path in a scratch directory --
CNN train -> freeze -> weight export -> mapt -> wrap -- and checks that the
device package and its inputs exist. Requires PyTorch and the compiled operators.
"""

from __future__ import annotations

import json
from pathlib import (
    Path,
)

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from deepmd.pt.apumd.entrypoints.train import (
    train_apumd,
)

# source/tests/pt/__init__.py pins the default device to an invalid cuda ordinal
# on purpose; this pipeline creates tensors without an explicit device.
try:
    torch.set_default_device("cpu")
except Exception:
    pass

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
    for name in ("config.npy", "weight.npy"):
        assert (out / name).is_file(), f"--export pt did not write apumd/{name}"
    assert not (out / "map.npy").exists(), "--export pt must not run mapt"
    assert not (out / "model.pb").exists(), "--export pt must not run wrap"
