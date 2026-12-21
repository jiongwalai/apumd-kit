# SPDX-License-Identifier: LGPL-3.0-or-later
"""Quantized neighbor masks and model-local APUMD tables."""

import numpy as np
import pytest
import torch

from deepmd.pt.apumd.descriptor.se_atten import (
    mask_quantized_neighbors,
    quantized_nlist,
    snapshot_descriptor_tables,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)


def test_table_snapshot_is_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(apumd_cfg, "map", {"s": [np.ones((1, 1))]})
    monkeypatch.setattr(apumd_cfg, "dscp", {"M1": 4})
    monkeypatch.setattr(apumd_cfg, "nbit", {"NBIT_FIXD_FL": 23})
    first = snapshot_descriptor_tables()
    apumd_cfg.map["s"][0][0, 0] = 9
    apumd_cfg.dscp["M1"] = 8
    apumd_cfg.nbit["NBIT_FIXD_FL"] = 12
    assert first.map["s"][0][0, 0] == 1
    assert first.dscp["M1"] == 4
    assert first.nbit["NBIT_FIXD_FL"] == 23


def test_mask_virtual_sites_and_missing_neighbors() -> None:
    # Nonzero radial averages can reconstruct a nonzero vector from a padded slot.
    types = torch.tensor([[1, -1, 0]], device="cpu")
    nlist = torch.tensor([[[2, -1, 1], [0, 2, -1]]], device="cpu")
    nlist, neighbors = quantized_nlist(nlist, types)
    assert nlist.tolist() == [[[2, -1, -1], [-1, -1, -1]]]
    r4 = torch.ones((2, 12), device="cpu", requires_grad=True)
    switch = torch.ones((6, 1), device="cpu", requires_grad=True)
    out, sw = mask_quantized_neighbors(r4, switch, nlist, types)
    assert neighbors.tolist() == [[[0, -1, -1], [-1, -1, -1]]]
    assert out.shape == r4.shape
    assert sw.shape == switch.shape
    # Only the radial term of each real center's padded slots can contribute.
    assert out[0].tolist() == [1.0] * 4 + [1.0, 0.0, 0.0, 0.0] * 2
    assert torch.count_nonzero(out[1]) == 0
    assert sw.flatten().tolist() == [1.0] + [0.0] * 5
    (out.sum() + sw.sum()).backward()
    torch.testing.assert_close(r4.grad, out)
    torch.testing.assert_close(switch.grad, sw)
