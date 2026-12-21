# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import annotations

import json
from collections import (
    OrderedDict,
)
from pathlib import Path

import numpy as np
import pytest
import torch
from deepmd.pt.apumd.entrypoints.freeze import (
    save_weight_pt,
)
from deepmd.pt.apumd.entrypoints.train import (
    _make_qnn_step0_input,
    _resolve_qnn_policy,
    normalized_input,
    normalized_input_qnn,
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
    ref_dir = Path(__file__).resolve().parent / "apumd" / "ref"
    ref_weight = np.load(ref_dir / "weight_v1_cnn.npy", allow_pickle=True)[0]
    state = OrderedDict()
    for key, val in ref_weight.items():
        if isinstance(val, np.ndarray):
            state[key] = torch.tensor(val)
    model = _DummyModel(state)

    out_weight = tmp_path / "weight_pt.npy"
    out_map = tmp_path / "map_pt.npy"
    out_model = tmp_path / "model.pb"
    # Wrapping writes hardware settings back to the input configuration.
    ref_config = ref_dir / "config_v1_cnn.npy"
    original_config = ref_config.read_bytes()
    config_path = tmp_path / ref_config.name
    config_path.write_bytes(original_config)
    config_file = str(config_path)

    dic = save_weight_pt(model, str(out_weight))
    assert "train_attr.min_nbor_dist" in dic

    mapt = MapTable(config_file, str(out_weight), str(out_map)).build_map()
    assert "s" in mapt and "g" in mapt and "cfg_u2s" in mapt

    wrap_obj = Wrap(config_file, str(out_weight), str(out_map), str(out_model))
    bcfg = wrap_obj.wrap_dscp()
    assert isinstance(bcfg, str)
    assert len(bcfg) > 0
    wrap_obj.wrap()
    assert ref_config.read_bytes() == original_config
    assert out_model.exists()
    assert out_model.stat().st_size > 0


@pytest.mark.parametrize(
    ("overrides", "start_lr", "stop_lr"),
    [
        (None, 1e-3, 3e-8),
        ({}, 1e-3, 3e-8),
        ({"qnn_start_lr": 1e-8}, 1e-8, 1e-8),
        ({"qnn_start_lr": 1e-7, "qnn_stop_lr": 1e-9}, 1e-7, 1e-9),
    ],
)
def test_normalized_input_from_apumd_block_only(
    tmp_path: Path, overrides: dict | None, start_lr: float, stop_lr: float
) -> None:
    input_json = tmp_path / "train.json"
    # The model is derived from the apumd block; model.* is ignored (B3).
    jdata = {
        "apumd": {
            "version": 1,
            "max_nnei": 128,
            "fea_size": 32,
            "net_size": 128,
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "type_map": ["O", "H"],
        },
        "model": {
            "descriptor": {
                "type": "se_atten",
                "sel": [60, 60],
                "rcut": 9.0,
                "rcut_smth": 1.0,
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
    }
    policy = None
    if overrides is not None:
        jdata["apumd"].update(overrides)
        policy = _resolve_qnn_policy(jdata)
    input_json.write_text(json.dumps(jdata), encoding="utf-8")

    cnn = normalized_input(
        str(input_json), str(tmp_path / "cnn"), str(tmp_path / "cnn/config.npy")
    )
    dscp = cnn["model"]["descriptor"]
    assert dscp["type"] == "se_atten"
    assert dscp["type_one_side"] is True
    assert dscp["sel"] == 128
    assert dscp["rcut"] == 6.0
    assert cnn["model"]["fitting_net"]["activation_function"] == "tanh4"

    qnn = normalized_input_qnn(
        cnn,
        str(tmp_path / "qnn"),
        str(tmp_path / "cnn/config.npy"),
        str(tmp_path / "cnn/weight.npy"),
        str(tmp_path / "cnn/map.npy"),
        qnn_policy=policy,
    )
    assert qnn["learning_rate"] == {
        "type": "exp",
        "start_lr": start_lr,
        "stop_lr": stop_lr,
        "decay_steps": 2500,
    }


def test_make_qnn_step0_input(tmp_path: Path):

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
