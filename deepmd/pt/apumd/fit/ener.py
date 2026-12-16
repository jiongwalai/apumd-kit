# SPDX-License-Identifier: LGPL-3.0-or-later
"""PT APUMD fitting helpers.

Provides ApumdFittingLayer for CNN (tanh4), QNN (quantize+matmul_fitnet+tanh4_flt),
and V1 tweight branch. CNN stage uses tanh4 only in fitting; descriptor embedding
activation is unchanged.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

log = logging.getLogger(__name__)

from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.network import (
    matmul_fitnet_apumd,
    quantize_apumd,
    tanh4,
    tanh4_flt_apumd,
)

__all__ = [
    "ApumdFittingLayer",
    "apply_qnn_restore_policy",
    "apumd_fitting_forward",
    "forward_fitting_net_apumd",
    "one_layer_apumd",
]


class ApumdFittingLayer(nn.Module):
    """Single APUMD fitting layer with CNN tanh4, QNN quantize+matmul_fitnet+tanh4_flt, V1 tweight.

    - CNN: linear + tanh4 (no quantize, descriptor embedding unchanged)
    - QNN: quantize(x) -> matmul_fitnet -> quantize -> +b -> quantize -> tanh4_flt
    - V1: first layer adds tweight branch: output += x_tebd @ tweight
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        is_first_layer: bool = False,
        is_final_layer: bool = False,
        use_tweight: bool = False,
        ntavc: int = 0,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.is_first_layer = is_first_layer
        self.is_final_layer = is_final_layer
        self.use_tweight = use_tweight and is_first_layer and ntavc > 0
        self.ntavc = ntavc

        nd = in_dim - ntavc if self.use_tweight else in_dim
        self.matrix = nn.Parameter(torch.empty(nd, out_dim))
        self.bias = nn.Parameter(torch.empty(out_dim))
        if self.use_tweight:
            self.tweight = nn.Parameter(torch.empty(ntavc, out_dim))
        else:
            self.register_parameter("tweight", None)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.matrix, std=0.01)
        nn.init.zeros_(self.bias)
        if self.tweight is not None:
            nn.init.normal_(self.tweight, std=0.01)

    def forward(
        self,
        x: torch.Tensor,
        activation_fn: callable | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input [N, in_dim]. For V1 first layer, last ntavc dims are type embedding.
            activation_fn: Ignored; CNN uses tanh4, QNN uses tanh4_flt internally.
        """
        cfg = apumd_cfg
        qnn = cfg.enable and cfg.quantize_fitting_net

        if self.use_tweight:
            nd = self.in_dim - self.ntavc
            x_main = x[..., :nd]
            x_tebd = x[..., nd:]
        else:
            x_main = x

        if qnn:
            nbit_data_fl = cfg.nbit["NBIT_FIT_DATA_FL"]
            nbit_short_fl = cfg.nbit["NBIT_FIT_SHORT_FL"]
            norm_mode = 0 if self.is_final_layer else 1

            w = quantize_apumd(self.matrix, 1, nbit_data_fl, nbit_data_fl, -1)
            b = quantize_apumd(self.bias, 1, nbit_data_fl, nbit_data_fl, -1)
            xq = quantize_apumd(x_main, 1, nbit_data_fl, nbit_data_fl, -1)
            wx = matmul_fitnet_apumd(xq, w, nbit_data_fl, nbit_short_fl, norm_mode)
            wx = quantize_apumd(wx, 1, nbit_data_fl, nbit_data_fl - 2, -1)

            if self.use_tweight:
                wx2 = torch.matmul(x_tebd, self.tweight)
                wx2 = quantize_apumd(wx2, 1, nbit_data_fl, nbit_data_fl, -1)
                wx = wx + wx2

            wxb = quantize_apumd(wx + b, 1, nbit_data_fl, nbit_data_fl, -1)
            if activation_fn is not None and not self.is_final_layer:
                y = tanh4_flt_apumd(wxb)
            else:
                y = wxb
            y = quantize_apumd(y, 1, nbit_data_fl, nbit_data_fl, -1)
        else:
            hidden = torch.matmul(x_main, self.matrix) + self.bias
            if self.use_tweight:
                hidden = hidden + torch.matmul(x_tebd, self.tweight)
            if activation_fn is not None and not self.is_final_layer:
                y = tanh4(hidden)
            else:
                y = hidden
        return y


def one_layer_apumd(
    inputs: torch.Tensor,
    outputs_size: int,
    activation_fn: callable | None = None,
    final_layer: bool = False,
    layer_idx: int = 0,
) -> torch.Tensor:
    """One APUMD fitting layer (functional style, uses apumd_cfg).

    CNN: tanh4 activation. QNN: quantize + matmul_fitnet + tanh4_flt.
    V1 first layer (layer_idx==0): tweight branch.
    """
    cfg = apumd_cfg
    if not cfg.enable:
        raise RuntimeError("one_layer_apumd requires apumd_cfg.enable")

    use_tweight = (
        cfg.version == 1
        and layer_idx == 0
        and "NTAVC" in cfg.fitn
        and cfg.fitn["NTAVC"] > 0
    )
    ntavc = cfg.fitn.get("NTAVC", 0) if use_tweight else 0
    in_dim = inputs.shape[-1]

    layer = ApumdFittingLayer(
        in_dim=in_dim,
        out_dim=outputs_size,
        is_first_layer=(layer_idx == 0),
        is_final_layer=final_layer,
        use_tweight=use_tweight,
        ntavc=ntavc,
    )
    layer = layer.to(inputs.device, inputs.dtype)
    return layer(inputs, activation_fn=activation_fn)


def _restore_descriptor_weights_from_apumd(descriptor_module: nn.Module) -> None:
    """Load descriptor embedding and type embedding weights from apumd_cfg.weight.

    Restores:
    - filter_type_all.matrix_1~3 / bias_1~3 (main embedding net)
    - filter_type_all.matrix_1~3_two_side_ebd (strip embedding net)
    - type_embed_net.matrix_1 / bias_1 (type embedding net)
    """
    weight = apumd_cfg.weight
    if not weight:
        return

    from deepmd.pt.apumd.utils.weight import (
        get_filter_weight,
        get_filter_type_weight,
        get_type_embedding_weight,
    )

    def _try_set(layer, w_np, b_np, idt_np=None):
        if w_np is not None and hasattr(layer, "matrix"):
            w_t = torch.tensor(
                w_np, dtype=layer.matrix.dtype, device=layer.matrix.device
            )
            if w_t.shape == layer.matrix.shape:
                layer.matrix.data.copy_(w_t)
            elif (
                w_t.shape[0] <= layer.matrix.shape[0]
                and w_t.shape[1] == layer.matrix.shape[1]
            ):
                layer.matrix.data[: w_t.shape[0], :] = w_t
        if b_np is not None and hasattr(layer, "bias") and layer.bias is not None:
            b_t = torch.tensor(
                b_np.flatten(), dtype=layer.bias.dtype, device=layer.bias.device
            )
            if b_t.shape == layer.bias.shape:
                layer.bias.data.copy_(b_t)
        if idt_np is not None and hasattr(layer, "idt") and layer.idt is not None:
            idt_t = torch.tensor(
                idt_np.flatten(), dtype=layer.idt.dtype, device=layer.idt.device
            )
            if idt_t.shape == layer.idt.shape:
                layer.idt.data.copy_(idt_t)

    # Type embedding: descriptor.type_embedding.embedding (TypeEmbedNetConsistent)
    tebd = getattr(descriptor_module, "type_embedding", None)
    if tebd is not None:
        emb = getattr(tebd, "embedding", None) or getattr(tebd, "embedding_net", None)
        emb_net = getattr(emb, "embedding_net", emb) if emb is not None else None
        if emb_net is not None:
            layers = getattr(emb_net, "layers", None)
            if layers is not None:
                for ll, layer in enumerate(layers, start=1):
                    w_np, b_np, _ = get_type_embedding_weight(weight, ll)
                    _try_set(layer, w_np, b_np)

    # Main embedding: descriptor.se_atten.filter_layers or descriptor.filter_layers
    se_atten = getattr(descriptor_module, "se_atten", descriptor_module)
    fl = getattr(se_atten, "filter_layers", None)
    if fl is not None:
        networks = getattr(fl, "networks", None)
        if networks is not None and len(networks) > 0:
            net = networks[0]
            net_layers = getattr(net, "layers", None)
            if net_layers is not None:
                for ll, layer in enumerate(net_layers, start=1):
                    w_np, b_np, idt_np = get_filter_weight(weight, 0, ll)
                    _try_set(layer, w_np, b_np, idt_np)

    # Strip embedding: descriptor.se_atten.filter_layers_strip
    fl_strip = getattr(se_atten, "filter_layers_strip", None)
    if fl_strip is not None:
        networks = getattr(fl_strip, "networks", None)
        if networks is not None and len(networks) > 0:
            net = networks[0]
            net_layers = getattr(net, "layers", None)
            if net_layers is not None:
                for ll, layer in enumerate(net_layers, start=1):
                    w_np, b_np, idt_np = get_filter_type_weight(weight, ll)
                    _try_set(layer, w_np, b_np, idt_np)

    log.info(
        "APUMD: restored descriptor (embedding + type_embed) weights from apumd_cfg.weight"
    )


def _restore_fitting_weights_from_apumd(fitting_module: nn.Module) -> None:
    """Load fitting network weights from apumd_cfg.weight into the PT model.

    This mirrors TF's behavior of using get_constant_initializer(apumd_cfg.weight, ...)
    to initialize fitting layer matrix/bias from weight.npy at graph build time.
    """
    from deepmd.pt.apumd.utils.weight import get_fitnet_weight

    weight = apumd_cfg.weight
    if not weight:
        return

    layers = getattr(fitting_module, "filter_layers", None)
    if layers is None:
        return
    networks = getattr(layers, "networks", None)
    if networks is None:
        return

    from deepmd.pt.apumd.utils.weight import get_type_weight

    nlayer_fit = int(apumd_cfg.fitn.get("nlayer_fit", 4))
    for net_idx, net in enumerate(networks):
        net_layers = getattr(net, "layers", None)
        if net_layers is None:
            continue
        type_i = 0 if apumd_cfg.version == 1 else net_idx
        for ll_idx, layer in enumerate(net_layers):
            w_np, b_np, idt_np = get_fitnet_weight(weight, type_i, ll_idx, nlayer_fit)
            if w_np is not None and hasattr(layer, "matrix"):
                w_t = torch.tensor(
                    w_np, dtype=layer.matrix.dtype, device=layer.matrix.device
                )
                if w_t.shape == layer.matrix.shape:
                    layer.matrix.data.copy_(w_t)
                elif (
                    w_t.shape[0] <= layer.matrix.shape[0]
                    and w_t.shape[1] == layer.matrix.shape[1]
                ):
                    layer.matrix.data[: w_t.shape[0], :] = w_t
            if b_np is not None and hasattr(layer, "bias") and layer.bias is not None:
                b_t = torch.tensor(
                    b_np.flatten(), dtype=layer.bias.dtype, device=layer.bias.device
                )
                if b_t.shape == layer.bias.shape:
                    layer.bias.data.copy_(b_t)
            # V1 first fitting layer: restore tweight (type-embedding branch)
            if ll_idx == 0 and apumd_cfg.version == 1:
                tw_np = get_type_weight(weight, 0)
                if tw_np is not None and hasattr(layer, "matrix"):
                    tw_t = torch.tensor(
                        tw_np, dtype=layer.matrix.dtype, device=layer.matrix.device
                    )
                    if hasattr(layer, "tweight") and layer.tweight is not None:
                        if tw_t.shape == layer.tweight.shape:
                            layer.tweight.data.copy_(tw_t)
                    elif layer.matrix.shape[0] > tw_t.shape[0]:
                        nd = layer.matrix.shape[0] - tw_t.shape[0]
                        layer.matrix.data[nd:, :] = tw_t
    log.info("APUMD: restored fitting network weights from apumd_cfg.weight")


def apply_qnn_restore_policy(
    descriptor_module: nn.Module, fitting_module: nn.Module
) -> None:
    """Apply QNN restore trainability policy and load weights from apumd_cfg.weight.

    - restore_descriptor=True: freeze descriptor parameters, load descriptor weights
    - restore_fitting_net=True: load fitting weights from apumd_cfg.weight, keep trainable
    """
    if apumd_cfg.enable and (
        apumd_cfg.restore_descriptor or apumd_cfg.restore_fitting_net
    ):
        _restore_descriptor_weights_from_apumd(descriptor_module)
    if apumd_cfg.enable and apumd_cfg.restore_descriptor:
        for p in descriptor_module.parameters():
            p.requires_grad = False
    if apumd_cfg.enable and apumd_cfg.restore_fitting_net:
        _restore_fitting_weights_from_apumd(fitting_module)
        for p in fitting_module.parameters():
            p.requires_grad = True


def apumd_fitting_forward(
    net: torch.nn.Module,
    x: torch.Tensor,
    *,
    version: int,
    ntavc: int,
    quantize_fitting: bool,
    nbit_data_fl: int,
    nbit_short_fl: int,
) -> torch.Tensor:
    """APUMD fitting forward aligned with TF ``one_layer_apumd`` (CNN: tanh4; QNN: quantize).

    Same math as the former ``forward_fitting_net_apumd`` but with explicit hyper-parameters
    (no global ``apumd_cfg``) so training, eager eval, and TorchScript/JIT use one path.

    V1 layer 0: split descriptor / type-embedding (NTAVC) like TF; ``tweight`` or matrix slice.
    """
    layers = getattr(net, "layers", None)
    if layers is None:
        return net(x)
    y = x
    qnn = quantize_fitting
    num_layers = len(layers)
    for li, layer in enumerate(layers):
        x_in = y
        is_final = li == num_layers - 1
        act_name = getattr(layer, "activate_name", None)
        has_act = (
            (not is_final)
            and (act_name is not None)
            and (str(act_name).lower() not in ("none", "linear"))
        )
        use_tweight = version == 1 and li == 0 and ntavc > 0
        tw: torch.Tensor | None = None
        if use_tweight:
            nd = x_in.shape[-1] - ntavc
            x_main = x_in[..., :nd]
            x_tebd = x_in[..., nd:]
            if hasattr(layer, "tweight") and (getattr(layer, "tweight") is not None):
                tw = layer.tweight
            elif layer.matrix.shape[0] >= nd + ntavc:
                tw = layer.matrix[nd : nd + ntavc, :]
            w_main = (
                layer.matrix[:nd, :] if layer.matrix.shape[0] >= nd else layer.matrix
            )
        else:
            x_main = x_in
            w_main = layer.matrix
        if qnn:
            wq = quantize_apumd(w_main, 1, nbit_data_fl, nbit_data_fl, -1)
            bq = (
                quantize_apumd(layer.bias, 1, nbit_data_fl, nbit_data_fl, -1)
                if layer.bias is not None
                else None
            )
            xq = quantize_apumd(x_main, 1, nbit_data_fl, nbit_data_fl, -1)
            norm_mode = 0 if is_final else 1
            y = matmul_fitnet_apumd(xq, wq, nbit_data_fl, nbit_short_fl, norm_mode)
            y = quantize_apumd(y, 1, nbit_data_fl, nbit_data_fl - 2, -1)
            if use_tweight and tw is not None:
                wx2 = torch.matmul(x_tebd, tw)
                wx2 = quantize_apumd(wx2, 1, nbit_data_fl, nbit_data_fl, -1)
                y = y + wx2
            if bq is not None:
                y = quantize_apumd(y + bq, 1, nbit_data_fl, nbit_data_fl, -1)
            if has_act:
                y = tanh4_flt_apumd(y)
            y = quantize_apumd(y, 1, nbit_data_fl, nbit_data_fl, -1)
        else:
            y = torch.matmul(x_main, w_main)
            if use_tweight and tw is not None:
                y = y + torch.matmul(x_tebd, tw)
            if layer.bias is not None:
                y = y + layer.bias
            if has_act:
                y = tanh4(y)
        if getattr(layer, "idt", None) is not None:
            y = y * layer.idt
        if getattr(layer, "resnet", False):
            if x_in.shape[-1] == y.shape[-1]:
                y = y + x_in
            elif 2 * x_in.shape[-1] == y.shape[-1]:
                y = y + torch.concat([x_in, x_in], dim=-1)
    return y


def forward_fitting_net_apumd(net, x, atype=None):  # type: ignore[no-untyped-def]
    """Run fitting network with APUMD policy (reads live ``apumd_cfg``).

    Wrapper around :func:`apumd_fitting_forward` for tests and scripts. Weight restore
    from ``apumd_cfg.weight`` is handled at model build time by ``apply_qnn_restore_policy``.
    """
    cfg = apumd_cfg
    return apumd_fitting_forward(
        net,
        x,
        version=int(cfg.version),
        ntavc=int(cfg.fitn.get("NTAVC", 0)),
        quantize_fitting=bool(cfg.enable and cfg.quantize_fitting_net),
        nbit_data_fl=int(cfg.nbit.get("NBIT_FIT_DATA_FL", 23)),
        nbit_short_fl=int(cfg.nbit.get("NBIT_FIT_SHORT_FL", 19)),
    )
