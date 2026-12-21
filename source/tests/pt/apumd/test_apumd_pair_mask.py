# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise real pair masks on QNN tables and the floating SeA CNN path."""

from pathlib import Path

import pytest
import torch

from deepmd.pt.apumd.descriptor.se_atten import (
    mask_quantized_neighbors,
    snapshot_descriptor_tables,
)
from deepmd.pt.apumd.utils.config import apumd_cfg
from deepmd.pt.model.descriptor import prod_env_mat
from deepmd.pt.model.descriptor.dpa1 import DescrptDPA1
from deepmd.pt.model.descriptor.se_a import DescrptBlockSeA
from deepmd.pt.utils.exclude_mask import PairExcludeMask


def test_exclusion_preserves_padding() -> None:
    atype = torch.tensor([[0, 1, 0]])
    nlist = torch.tensor([[[1, 2, -1], [0, -1, -1]]])
    pairs = PairExcludeMask(2, [(0, 1)]).cpu()(nlist, atype).bool()
    r4 = torch.ones(2, 12, requires_grad=True)
    switch = torch.ones(6, 1, requires_grad=True)
    out, sw = mask_quantized_neighbors(r4, switch, nlist, atype, pairs)
    assert out[0].tolist() == [0.0] * 4 + [1.0] * 4 + [1.0, 0.0, 0.0, 0.0]
    assert out[1].tolist() == [0.0] * 4 + [1.0, 0.0, 0.0, 0.0] * 2
    assert sw.flatten().tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    (out.sum() + sw.sum()).backward()
    torch.testing.assert_close(r4.grad, out)
    torch.testing.assert_close(switch.grad, sw)


@pytest.mark.parametrize("backend", ["pt", "pt_expt"])
def test_qnn_excluded_edge(backend: str) -> None:
    ref = Path(__file__).resolve().parent / "ref"
    apumd_cfg.init_from_jdata(
        {
            "enable": True,
            "version": 1,
            "max_nnei": 128,
            "fea_size": 32,
            "net_size": 128,
            "quantize_descriptor": True,
            "config_file": str(ref / "config_v1_cnn.npy"),
            "weight_file": str(ref / "weight_v1_cnn.npy"),
            "map_file": str(ref / "map_v1_cnn.npy"),
        }
    )
    apumd_cfg.set_ntype(2)
    opts = {
        "ntypes": 2,
        "rcut": 7.0,
        "rcut_smth": 0.5,
        "sel": 128,
        "neuron": [8, 16, 32],
        "axis_neuron": 4,
        "attn_layer": 0,
        "tebd_input_mode": "strip",
        "concat_output_tebd": False,
        "exclude_types": [(0, 1)],
        "seed": 42,
    }
    atype = torch.tensor([[0, 1, 0]])
    nlist = torch.full((1, 1, 128), -1, dtype=torch.int64)
    nlist[0, 0, :2] = torch.tensor([1, 2])
    coord = torch.tensor(
        [[0.0, 0.0, 0.0, 2.5, 0.1, 0.0, 0.0, 2.2, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    if backend == "pt":
        with apumd_cfg.model_build():
            block = DescrptDPA1(**opts).se_atten.cpu()
        features, _, _, _, sw = block(
            nlist, coord, atype, torch.zeros(1, 3, block.tebd_dim)
        )
    else:
        from deepmd.pt_expt.apumd.descriptor import quantize_forward
        from deepmd.pt_expt.descriptor.dpa1 import DescrptDPA1 as ExptDPA1

        desc = ExptDPA1(**opts).cpu()
        desc._apumd_tables = snapshot_descriptor_tables()
        features, _, _, _, sw = quantize_forward(desc, nlist, coord, atype)
    assert sw.flatten()[:3].tolist() == [0.0, 1.0, 0.0]
    (grad,) = torch.autograd.grad(features.sum(), coord)
    assert torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[:, 3:6]) == 0
    assert torch.count_nonzero(grad[:, 6:]) > 0


@pytest.mark.parametrize("apumd", [False, True])
def test_se_a_cnn_contraction(apumd: bool) -> None:
    apumd_cfg.enable = apumd
    apumd_cfg.quantize_descriptor = False
    apumd_cfg.dscp["NIX"] = 4
    with apumd_cfg.model_build():
        block = DescrptBlockSeA(
            rcut=6.0, rcut_smth=0.5, sel=[3], neuron=[4], axis_neuron=2, seed=4
        ).cpu()
    # The device normalization must come from this model, not the next build.
    apumd_cfg.dscp["NIX"] = 8
    coord = torch.tensor([[0.0, 0.0, 0.0, 1.234, 0.51, 0.0]], dtype=torch.float64)
    atype = torch.tensor([[0, 0]])
    nlist = torch.tensor([[[1, -1, -1], [0, -1, -1]]])
    result, rotation, _, _, _ = block(nlist, coord, atype)
    env, _, _ = prod_env_mat(coord, nlist, atype, block.mean, block.stddev, 6.0, 0.5)
    env = env.reshape(2, 3, 4)
    embed = block.filter_layers.networks[0](env[..., :1])
    moment = embed.transpose(1, 2) @ env / (4 if apumd else 3)
    full = moment @ moment.transpose(1, 2)
    if apumd:
        expected = torch.stack(
            [torch.roll(full[:, i], -i, dims=-1)[:, :2] for i in range(4)], 1
        )
    else:
        expected = full[..., :2]
    torch.testing.assert_close(
        result, expected.reshape(1, 2, 8), atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(rotation, moment[:, :, 1:].reshape(1, 2, 4, 3))
