# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import annotations

import torch
from torch import nn

from deepmd.pt.apumd.fit.ener import (
    forward_fitting_net_apumd,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)

# source/tests/pt/__init__.py pins the default device to an invalid cuda ordinal
# on purpose; the APUMD fitting path creates tensors without an explicit device.
try:
    torch.set_default_device("cpu")
except Exception:
    pass


class _DummyLayer(nn.Module):
    def __init__(
        self, matrix: torch.Tensor, bias: torch.Tensor, activate_name: str | None
    ) -> None:
        super().__init__()
        self.matrix = nn.Parameter(matrix.clone().detach())
        self.bias = nn.Parameter(bias.clone().detach())
        self.activate_name = activate_name
        self.idt = None
        self.resnet = False


class _DummyNet(nn.Module):
    def __init__(self, layers: list[nn.Module]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)


def test_forward_fitting_v1_tweight_fallback_from_layer0_matrix():
    # V1, first layer: x = [descriptor(2), tebd(2)] and matrix stores [w_main(2), w_tweight(2)].
    apumd_cfg.enable = True
    apumd_cfg.version = 1
    apumd_cfg.quantize_fitting_net = False
    apumd_cfg.fitn["NTAVC"] = 2

    # matrix rows: first 2 rows are main branch, last 2 rows act as tweight.
    mat = torch.tensor(
        [
            [1.0, 0.0],  # main
            [0.0, 1.0],  # main
            [2.0, 0.0],  # tweight
            [0.0, 3.0],  # tweight
        ],
        dtype=torch.float64,
    )
    bias = torch.tensor([0.1, -0.2], dtype=torch.float64)
    layer0 = _DummyLayer(mat, bias, activate_name=None)
    net = _DummyNet([layer0])

    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64)
    # Expected:
    # x_main @ [[1,0],[0,1]] = [1,2]
    # x_tebd @ [[2,0],[0,3]] = [6,12]
    # + bias = [7.1, 13.8]
    y = forward_fitting_net_apumd(net, x)
    torch.testing.assert_close(y, torch.tensor([[7.1, 13.8]], dtype=torch.float64))


def test_forward_fitting_has_act_false_for_linear():
    apumd_cfg.enable = True
    apumd_cfg.version = 1
    apumd_cfg.quantize_fitting_net = False
    apumd_cfg.fitn["NTAVC"] = 0

    mat = torch.tensor([[1.0]], dtype=torch.float64)
    bias = torch.tensor([0.0], dtype=torch.float64)
    layer = _DummyLayer(mat, bias, activate_name="linear")
    net = _DummyNet([layer])
    x = torch.tensor([[2.0]], dtype=torch.float64)
    y = forward_fitting_net_apumd(net, x)
    # linear activation should be treated as no activation
    torch.testing.assert_close(y, torch.tensor([[2.0]], dtype=torch.float64))
