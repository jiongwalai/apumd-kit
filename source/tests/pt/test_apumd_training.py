# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import annotations

import json
from collections import (
    OrderedDict,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.pt.apumd.entrypoints.freeze import (
    save_weight_pt,
)
from deepmd.pt.apumd.entrypoints.mapt import (
    MapTable,
)
from deepmd.pt.apumd.entrypoints.wrap import (
    Wrap,
)

pytestmark = pytest.mark.usefixtures("apumd_runtime")


class _DummyModel:
    def __init__(self, state: OrderedDict) -> None:
        self._state = state

    def state_dict(self):
        return self._state


def test_roundtrip_freeze_to_mapt_and_wrap(tmp_path: Path):
    tf_dir = Path(__file__).resolve().parents[1] / "tf"
    ref_weight = np.load(
        tf_dir / "nvnmd" / "ref" / "weight_v1_cnn.npy", allow_pickle=True
    )[0]
    state = OrderedDict()
    for key, val in ref_weight.items():
        if isinstance(val, np.ndarray):
            state[key] = torch.tensor(val)
    model = _DummyModel(state)

    out_weight = tmp_path / "weight_pt.npy"
    out_map = tmp_path / "map_pt.npy"
    out_model = tmp_path / "model.pb"
    config_file = str(tf_dir / "apumd" / "ref" / "config_v1_cnn.npy")

    dic = save_weight_pt(model, str(out_weight))
    assert "train_attr.min_nbor_dist" in dic

    mapt = MapTable(config_file, str(out_weight), str(out_map)).build_map()
    assert "s" in mapt and "g" in mapt and "cfg_u2s" in mapt

    wrap_obj = Wrap(config_file, str(out_weight), str(out_map), str(out_model))
    bcfg = wrap_obj.wrap_dscp()
    assert isinstance(bcfg, str)
    assert len(bcfg) > 0
    wrap_obj.wrap()
    assert out_model.exists()
    assert out_model.stat().st_size > 0


def test_normalized_input_qnn_lr_and_type_one_side(tmp_path: Path):
    try:
        from deepmd.pt.apumd.entrypoints.train import (
            normalized_input,
            normalized_input_qnn,
        )
    except Exception:
        pytest.skip("PT training entrypoint import unavailable in source-tree env")
    input_json = tmp_path / "train.json"
    jdata = {
        "model": {
            "descriptor": {
                "type": "se_a",
                "sel": [60, 60],
                "rcut": 6.0,
                "rcut_smth": 0.5,
                "neuron": [8, 16, 32],
                "axis_neuron": 4,
                "type_one_side": True,
            },
            "fitting_net": {"neuron": [128, 128, 128]},
            "type_map": ["O", "H"],
        },
        "learning_rate": {
            "type": "exp",
            "start_lr": 1e-3,
            "stop_lr": 3e-8,
            "decay_steps": 2500,
        },
        "training": {
            "disp_file": "lcurve.out",
            "save_ckpt": "model.ckpt",
            "numb_steps": 10,
        },
        "apumd": {"enable": True, "type_one_side": True},
    }
    input_json.write_text(json.dumps(jdata), encoding="utf-8")

    cnn = normalized_input(
        str(input_json), str(tmp_path / "cnn"), str(tmp_path / "cnn/config.npy")
    )
    assert cnn["model"]["descriptor"]["type_one_side"] is True

    qnn = normalized_input_qnn(
        cnn,
        str(tmp_path / "qnn"),
        str(tmp_path / "cnn/config.npy"),
        str(tmp_path / "cnn/weight.npy"),
        str(tmp_path / "cnn/map.npy"),
    )
    assert qnn["learning_rate"]["start_lr"] == 1e-8
    assert qnn["learning_rate"]["stop_lr"] == 1e-8


def test_make_qnn_step0_input(tmp_path: Path):
    try:
        from deepmd.pt.apumd.entrypoints.train import (
            _make_qnn_step0_input,
        )
    except Exception:
        pytest.skip("PT training entrypoint import unavailable in source-tree env")

    j = {
        "learning_rate": {
            "type": "exp",
            "start_lr": 1e-8,
            "stop_lr": 1e-8,
            "decay_steps": 2500,
        },
        "training": {"numb_steps": 10, "disp_file": "x", "save_ckpt": "y"},
    }
    j0 = _make_qnn_step0_input(j, str(tmp_path))
    assert j0["learning_rate"]["start_lr"] == 0.0
    assert j0["learning_rate"]["stop_lr"] == 0.0
    assert j0["training"]["numb_steps"] == 1
    assert j0["training"]["disp_file"].endswith("lcurve.step0.out")
