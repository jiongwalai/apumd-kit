# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD CNN padding, pair exclusions and virtual centers across backends."""

import copy

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.model.descriptor.dpa1 import (
    DescrptDPA1 as PTDescriptor,
)
from deepmd.pt.model.descriptor.se_a import (
    DescrptSeA,
)
from deepmd.pt_expt.descriptor.dpa1 import (
    DescrptDPA1 as ExptDescriptor,
)
from deepmd.pt_expt.descriptor.dpa1 import (
    _env_mat,
)


def test_cnn_padding_contributes_once() -> None:
    """Each real center has three vacant slots and one excluded neighbor."""
    state = DescrptDPA1(
        ntypes=2,
        sel=[4],
        rcut=6.0,
        rcut_smth=0.5,
        neuron=[4, 4],
        axis_neuron=4,
        attn_layer=0,
        tebd_input_mode="strip",
        smooth_type_embedding=True,
        concat_output_tebd=False,
        type_one_side=True,
        apumd_enable=True,
        apumd_two_side_strip=True,
        exclude_types=[(0, 1)],
        seed=42,
        precision="float64",
    ).serialize()
    # Nonzero angular means expose any leak from a missing vector.
    means = np.array([[1.0, 3, 2, 2], [0.5, 1, 3, 1]])
    state["@variables"]["davg"] = np.tile(means[:, None, :], (1, 4, 1))
    state["@variables"]["dstd"] = np.full((2, 4, 4), 2.0)
    dp = DescrptDPA1.deserialize(copy.deepcopy(state))
    pt = PTDescriptor.deserialize(copy.deepcopy(state)).cpu()
    expt = ExptDescriptor.deserialize(copy.deepcopy(state)).cpu()
    assert not dp.uses_graph_lower()
    assert not expt.uses_graph_lower()
    xyz = np.array([[0.0, 0, 0, 1.0, 0, 0, 0, 0, 0]])
    types = np.array([[0, 1, -1]], dtype=np.int64)
    neighbors = np.array(
        [[[1, -1, -1, -1], [0, -1, -1, -1], [-1, -1, -1, -1]]], dtype=np.int64
    )
    radial = np.array([-0.5, -0.25, 0.0])[:, None, None]
    moment = dp.se_atten.cal_g(radial, 0)[:, 0, :] * radial[:, 0, :] * (3 / 4)
    expected = np.stack(
        [moment * np.roll(moment, -j, axis=1) for j in range(4)], axis=-1
    ).reshape(1, 3, 16)
    assert np.count_nonzero(expected)
    features, rotation, *_ = dp.call(xyz, types, neighbors)
    np.testing.assert_allclose(features, expected, atol=1e-12, rtol=1e-12)
    assert not np.count_nonzero(rotation)
    coord = torch.as_tensor(xyz).requires_grad_(True)
    atype = torch.as_tensor(types)
    nlist = torch.as_tensor(neighbors)
    # Pass the virtual sentinel directly to the PT block. The enclosing
    # atomic model normally substitutes type zero before type embedding.
    pt_features, _, _, pt_rot, _ = pt.se_atten(
        nlist,
        coord,
        atype,
        pt.type_embedding(atype.clamp_min(0)),
        type_embedding=pt.type_embedding.get_full_embedding(coord.device),
    )
    expt_features, expt_rot, *_ = expt.call(coord, atype, nlist)
    for output, rotation in ((pt_features, pt_rot), (expt_features, expt_rot)):
        torch.testing.assert_close(output, torch.as_tensor(expected))
        assert not torch.count_nonzero(rotation)
        assert not torch.count_nonzero(torch.autograd.grad(output.sum(), coord)[0])

    # The fused PT-Expt prologue must provide the same inputs to its kernel.
    rr = _env_mat(expt, coord, atype, nlist)[5]
    target = torch.zeros_like(rr)
    target[:, 1:, :1] = torch.as_tensor(radial)
    torch.testing.assert_close(rr, target)


def test_qnn_se_a_requires_a_supported_descriptor() -> None:
    """The raw QNN lookup cannot consume a normalized se_e2_a matrix."""
    options = {"rcut": 6.0, "rcut_smth": 0.5, "sel": [1], "seed": 1}
    apumd_cfg.enable = True
    apumd_cfg.quantize_descriptor = True
    with apumd_cfg.model_build(), pytest.raises(ValueError, match=r"QNN.*se_e2_a"):
        DescrptSeA(**options)
    # The active global config alone must not affect normal models.
    assert not DescrptSeA(**options).sea._apumd_enable
