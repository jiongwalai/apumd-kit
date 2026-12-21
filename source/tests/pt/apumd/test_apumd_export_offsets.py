# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the energy offsets represented by an APUMD device package."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.pt.apumd.entrypoints.freeze import (
    weight_dict_from_state,
)
from deepmd.pt_expt.apumd import (
    model,
)
from deepmd.pt_expt.apumd.entrypoints import (
    train,
)


@pytest.mark.parametrize("zbl", [False, True])
def test_pt_standalone_export_adds_offsets_once(zbl: bool) -> None:
    base = "model.Default.atomic_model."
    child = base + "models.0." if zbl else base
    state = {
        child + "out_bias": torch.tensor([[[0.5], [1.25]]]),
        child + "fitting_net.bias_atom_e": torch.tensor([[1.0], [-2.0]]),
    }
    if zbl:
        state[base + "out_bias"] = torch.tensor([[[3.0], [-5.0]]])
        state[base + "models.1.out_bias"] = torch.full((1, 2, 1), 100.0)
    weights = weight_dict_from_state(state)
    expected = [4.5, -5.75] if zbl else [1.5, -0.75]
    for key in ("t_bias_atom_e", "fitting_attr.t_bias_atom_e"):
        np.testing.assert_array_equal(weights[key], expected)


def test_pt_expt_zbl_export_uses_composite_and_fitting_offsets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("apumd").mkdir()
    r = np.linspace(0.1, 7.2, 711)
    np.savetxt("short.txt", np.column_stack([r, *[np.exp(-r) * i for i in (1, 2, 3)]]))
    inputs = {
        "apumd": {
            "version": 1,
            "max_nnei": 128,
            "fea_size": 32,
            "net_size": 128,
            "type_map": ["Ge", "Te"],
            "rcut": 7.0,
            "rcut_smth": 0.5,
        },
        "model": {
            "use_srtab": "short.txt",
            "sw_rmin": 0.7,
            "sw_rmax": 1.0,
            "smin_alpha": 0.1,
        },
    }
    config = train._normalized_input(inputs, "input.json", qnn=False, qnn_numb_steps=0)
    net = model.build_model(config["model"])
    state = net.state_dict()
    for key, val in {
        "atomic_model.out_bias": [3.0, -5.0],
        "atomic_model.models.0.out_bias": [0.5, 1.25],
        "atomic_model.models.0.fitting_net.bias_atom_e": [1.0, -2.0],
        "atomic_model.models.1.out_bias": [100.0, 100.0],
    }.items():
        state[key].copy_(torch.tensor(val).reshape_as(state[key]))
    wrapped = {"model.Default." + k: v for k, v in state.items()}
    torch.save({"model": wrapped}, "model.pt")
    assert train._export_weight(config["model"], "model.pt", "weights.npy", None)
    weights = np.load("weights.npy", allow_pickle=True)[0]
    np.testing.assert_array_equal(weights["t_bias_atom_e"], [4.5, -5.75])
