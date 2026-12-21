# SPDX-License-Identifier: LGPL-3.0-or-later
"""Quantized execution for the standard PT fitting network."""

from typing import (
    Any,
)

import torch

from deepmd.pt.apumd.fit.ener import (
    apumd_fitting_layer_forward,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.model.network.mlp import (
    FittingNet,
)


class QNNFittingNet(FittingNet):
    """Keep the standard parameters and capture QNN options at construction."""

    def __init__(self, *args: Any, numb_fparam: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.numb_fparam = numb_fparam
        self.ntavc = (
            int(apumd_cfg.fitn.get("NTAVC", 0)) if apumd_cfg.version == 1 else 0
        )
        self.nbit_data_fl = int(apumd_cfg.nbit["NBIT_FIT_DATA_FL"])
        self.nbit_short_fl = int(apumd_cfg.nbit["NBIT_FIT_SHORT_FL"])

    @torch.jit.unused
    def _layer(self, x: torch.Tensor, index: int) -> torch.Tensor:
        """Use the same eager QNN operators for features and energy prediction."""
        layer = self.layers[index]
        final = index == len(self.layers) - 1
        return apumd_fitting_layer_forward(
            x,
            layer.matrix,
            layer.bias,
            ntavc=self.ntavc if index == 0 else 0,
            numb_fparam=self.numb_fparam if index == 0 else 0,
            tweight=None,
            is_final=final,
            has_act=not final,
            quantize_fitting=True,
            nbit_data_fl=self.nbit_data_fl,
            nbit_short_fl=self.nbit_short_fl,
            idt=layer.idt,
            resnet=layer.resnet,
        )

    def call_until_last(self, x: torch.Tensor) -> torch.Tensor:
        for index in range(len(self.layers) - 1):
            x = self._layer(x, index)
        return x

    def call_last(self, x: torch.Tensor) -> torch.Tensor:
        return self._layer(x, len(self.layers) - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.call_last(self.call_until_last(x))
