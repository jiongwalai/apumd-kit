# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import annotations

import copy
import os
from typing import TYPE_CHECKING

import numpy as np
import torch

from deepmd.pt.apumd.descriptor.se_a import (
    DescriptorTables,
    build_davg_dstd_pt,
    check_switch_range_pt,
    filter_GR2D_pt,
)
from deepmd.pt.apumd.utils.config import (
    ApumdConfig,
    apumd_cfg,
)
from deepmd.pt.apumd.utils.network import (
    add_flt_apumd,
    copy_flt_apumd,
    flt_apumd,
    map_flt_apumd,
    matmul_flt2fix_apumd,
    mul_flt_apumd,
)


if TYPE_CHECKING:
    from collections.abc import Iterable


def _flatten_cfg(cfgs: Iterable[Iterable[float]]) -> np.ndarray:
    return np.array([np.float64(v) for vs in cfgs for v in vs], dtype=np.float64)


_APUMD_DUMP_DONE_TAGS: set[str] = set()


def _dump_npz_once(tag: str, **arrays: torch.Tensor) -> None:
    dump_dir = os.environ.get("DP_APUMD_DUMP_DIR", "").strip()
    if (not dump_dir) or (tag in _APUMD_DUMP_DONE_TAGS):
        return
    os.makedirs(dump_dir, exist_ok=True)
    out = {}
    for key, val in arrays.items():
        if isinstance(val, torch.Tensor):
            out[key] = val.detach().cpu().numpy()
        else:
            out[key] = np.asarray(val)
    np.savez(os.path.join(dump_dir, f"{tag}.pt.npz"), **out)
    _APUMD_DUMP_DONE_TAGS.add(tag)


def snapshot_descriptor_tables(cfg: ApumdConfig = apumd_cfg) -> DescriptorTables:
    """Bind the current QNN lookup data to a single descriptor instance."""
    return DescriptorTables(
        copy.deepcopy(cfg.dscp),
        copy.deepcopy(cfg.nbit),
        copy.deepcopy(cfg.map),
    )


def quantized_nlist(
    nlist: torch.Tensor, extended_atype: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert edges to virtual atoms to padding before looking up distances."""
    nf, nloc, _ = nlist.shape
    neighbors = torch.gather(
        extended_atype, 1, nlist.clamp_min(0).reshape(nf, -1)
    ).reshape_as(nlist)
    valid = (nlist >= 0) & (neighbors >= 0) & (extended_atype[:, :nloc, None] >= 0)
    return nlist.masked_fill(~valid, -1), neighbors.masked_fill(~valid, -1)


def mask_quantized_neighbors(
    r4: torch.Tensor,
    recovered_switch: torch.Tensor,
    nlist: torch.Tensor,
    extended_atype: torch.Tensor,
    pair_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask virtual and excluded pairs while retaining radial padding."""
    valid = nlist >= 0
    # TF and the APUMD tables normalize a missing slot's raw zero to
    # -mean/std. Dropping that radial constant would change trained models.
    radial = (extended_atype[:, : nlist.shape[1], None] >= 0).expand_as(nlist)
    if pair_mask is not None:
        # Excluded real pairs contribute nothing, even after normalization.
        # A truly vacant slot is kept by PairExcludeMask.
        valid = valid & pair_mask
        radial = radial & pair_mask
    rows = r4.reshape(-1, 4)
    masked = torch.cat(
        (
            rows[:, :1].masked_fill(~radial.reshape(-1, 1), 0),
            rows[:, 1:].masked_fill(~valid.reshape(-1, 1), 0),
        ),
        dim=1,
    )
    return (
        masked.reshape_as(r4),
        recovered_switch.masked_fill(~valid.reshape_as(recovered_switch), 0),
    )


def descrpt2r4_pt(
    inputs: torch.Tensor, atype: torch.Tensor, *, tables: DescriptorTables | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map (r^2, x, y, z) to normalized R4 descriptor and switch k.

    Returns
    -------
    r4 : torch.Tensor
        Normalized descriptor [nloc, NIDP*4].
    k : torch.Tensor
        Switch function values [nloc*NIDP, 1].
    """
    cfg = apumd_cfg if tables is None else tables
    nidp = cfg.dscp["NIDP"]
    ndescrpt = nidp * 4
    x = inputs.reshape(-1, 4)
    u = flt_apumd(x[:, 0:1])
    rji = flt_apumd(x[:, 1:4])
    # 3-channel table: s, h, k (aligned with TF descrpt2shkr)
    table = np.concatenate(
        [cfg.map["s"][0], cfg.map["h"][0], cfg.map["k"][0]],
        axis=1,
    )
    table_grad = np.concatenate(
        [
            cfg.map["s_grad"][0],
            cfg.map["h_grad"][0],
            cfg.map["k_grad"][0],
        ],
        axis=1,
    )
    info = _flatten_cfg(cfg.map["cfg_u2s"])
    shk = map_flt_apumd(
        u,
        torch.tensor(table, dtype=u.dtype, device=u.device),
        torch.tensor(table_grad, dtype=u.dtype, device=u.device),
        torch.tensor(info, dtype=u.dtype, device=u.device),
    )
    s_raw = flt_apumd(shk[:, :, 0].reshape(-1, 1))
    h_raw = flt_apumd(shk[:, :, 1].reshape(-1, 1))
    k_raw = flt_apumd(shk[:, :, 2].reshape(-1, 1))
    # Per-type avg/std lookup — use davg/dstd directly (not inverted) to match
    # TF build_recovered: s_norm = (s - avg_s) / std_s with plain float ops,
    # then a single flt_apumd truncation.  The previous PT code used
    # davg_opp/dstd_inv with mul_flt_apumd and extra intermediate flt_apumd
    # calls, introducing additional truncation that diverged from TF/FPGA.
    dstd_inv = torch.tensor(cfg.map["dstd_inv"], dtype=s_raw.dtype, device=s_raw.device)
    davg_opp = torch.tensor(cfg.map["davg_opp"], dtype=s_raw.dtype, device=s_raw.device)
    atype_expand = atype.reshape(-1, 1).long()
    std_inv = dstd_inv.index_select(0, atype_expand.reshape(-1)).reshape(-1, 4)
    avg_opp = davg_opp.index_select(0, atype_expand.reshape(-1)).reshape(-1, 4)
    nloc = std_inv.shape[0]
    # Recover avg_s and std_s from davg_opp and dstd_inv
    avg_s = -avg_opp[:, 0:1]  # davg_opp = -davg
    std_s = 1.0 / std_inv[:, 0:1]  # dstd_inv = 1/dstd
    std_h = 1.0 / std_inv[:, 1:2]
    # TF parity: s_norm = (s - avg_s) / std_s  (plain float, one flt truncation)
    s = (s_raw.reshape(nloc, nidp) - avg_s) / std_s
    s = flt_apumd(s.reshape(-1, 1))
    # TF parity: h_norm = (h - 0) / std_h
    h = h_raw.reshape(nloc, nidp) / std_h
    h = flt_apumd(h.reshape(-1, 1))
    rxyz = flt_apumd(mul_flt_apumd(h, rji))
    r4 = torch.cat([s, rxyz], dim=1)
    _dump_npz_once(
        "level1_descrpt2r4",
        inputs=inputs.reshape(-1, 4),
        atype=atype.reshape(-1),
        u=u,
        rji=rji,
        s_raw=s_raw,
        h_raw=h_raw,
        k_raw=k_raw,
        avg_s=avg_s,
        std_s=std_s,
        s=s,
        h=h,
        r4=r4,
    )
    return r4.reshape(-1, ndescrpt), k_raw


def filter_lower_R42GR_pt(
    inputs_i: torch.Tensor,
    atype: torch.Tensor,
    nei_type_vec: torch.Tensor,
    recovered_switch: torch.Tensor,
    *,
    tables: DescriptorTables | None = None,
) -> torch.Tensor:
    """Compute G*R with TF-aligned formula: G = Gs + Gs * (Gt * k)."""
    cfg = apumd_cfg if tables is None else tables
    shape_i = inputs_i.shape
    m1 = cfg.dscp["M1"]
    ntype = cfg.dscp["ntype"]
    nidp = cfg.dscp["NIDP"]
    x = flt_apumd(inputs_i.reshape(-1, 4))
    x1, x2 = copy_flt_apumd(x)
    s = x1[:, 0:1]
    table = torch.tensor(cfg.map["g"][0], dtype=s.dtype, device=s.device)
    table_grad = torch.tensor(cfg.map["g_grad"][0], dtype=s.dtype, device=s.device)
    info = torch.tensor(
        _flatten_cfg(cfg.map["cfg_s2g"]), dtype=s.dtype, device=s.device
    )
    gs = flt_apumd(map_flt_apumd(s, table, table_grad, info)).reshape(-1, m1)
    two_embd = torch.tensor(cfg.map["gt"], dtype=s.dtype, device=s.device)
    atype_expand = atype.reshape(-1, 1)
    idx_i = atype_expand * (ntype + 1)
    nei_type_safe = torch.where(
        nei_type_vec < 0,
        torch.full_like(nei_type_vec, ntype),
        nei_type_vec,
    )
    idx = (idx_i + nei_type_safe.reshape(-1, nidp)).reshape(-1).long()
    gt = flt_apumd(two_embd.index_select(0, idx)).reshape(-1, m1)
    # TF parity: Gt_k = Gt * k -> flt -> G2 = Gs * Gt_k -> G = Gs + G2 -> flt
    gt_k = flt_apumd(gt * recovered_switch.reshape(-1, 1))
    g2 = mul_flt_apumd(gs, gt_k)
    g = flt_apumd(add_flt_apumd(gs, g2)).reshape(-1, shape_i[1] // 4, m1)
    x2 = x2.reshape(-1, shape_i[1] // 4, 4)
    gr = matmul_flt2fix_apumd(x2.transpose(1, 2), g, 23)
    _dump_npz_once(
        "level2_filter_lower",
        inputs_i=inputs_i,
        atype=atype.reshape(-1),
        nei_type_vec=nei_type_vec,
        recovered_switch=recovered_switch,
        gs=gs,
        gt=gt,
        gt_k=gt_k,
        g2=g2,
        g=g,
        gr=gr,
    )
    return gr


__all__ = [
    "build_davg_dstd_pt",
    "check_switch_range_pt",
    "descrpt2r4_pt",
    "filter_GR2D_pt",
    "filter_lower_R42GR_pt",
    "mask_quantized_neighbors",
    "quantized_nlist",
    "snapshot_descriptor_tables",
]
