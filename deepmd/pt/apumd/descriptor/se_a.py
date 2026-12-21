# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import annotations

import os
from typing import NamedTuple

import numpy as np
import torch

from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.network import (
    copy_flt_apumd,
    flt_apumd,
    map_flt_apumd,
    matmul_flt2fix_apumd,
    matmul_flt_apumd,
    mul_flt_apumd,
    quantize_apumd,
)
from deepmd.pt.apumd.utils.weight import (
    get_normalize,
)


def build_davg_dstd_pt():
    return get_normalize(apumd_cfg.weight)


def check_switch_range_pt(davg, dstd) -> None:
    if (davg is not None) and (dstd is not None):
        apumd_cfg.get_s_range(davg, dstd)


def _flatten_cfg(cfgs):
    return np.array([np.float64(v) for vs in cfgs for v in vs], dtype=np.float64)


_APUMD_DUMP_ONCE_DONE = False


def _dump_npz_once(tag: str, **arrays: torch.Tensor) -> None:
    global _APUMD_DUMP_ONCE_DONE
    dump_dir = os.environ.get("DP_APUMD_DUMP_DIR", "").strip()
    if (not dump_dir) or _APUMD_DUMP_ONCE_DONE:
        return
    os.makedirs(dump_dir, exist_ok=True)
    out = {}
    for key, val in arrays.items():
        if isinstance(val, torch.Tensor):
            out[key] = val.detach().cpu().numpy()
        else:
            out[key] = np.asarray(val)
    np.savez(os.path.join(dump_dir, f"{tag}.pt.npz"), **out)
    _APUMD_DUMP_ONCE_DONE = True


def descrpt2r4_pt(inputs: torch.Tensor, natoms: torch.Tensor) -> torch.Tensor:
    _ = apumd_cfg.dscp["ntype"]
    nidp = apumd_cfg.dscp["NIDP"]
    ndescrpt = nidp * 4
    x = inputs.reshape(-1, 4)
    u = flt_apumd(x[:, 0:1])
    rij = flt_apumd(x[:, 1:4])
    table = np.concatenate([apumd_cfg.map["s"][0], apumd_cfg.map["h"][0]], axis=1)
    table_grad = np.concatenate(
        [apumd_cfg.map["s_grad"][0], apumd_cfg.map["h_grad"][0]], axis=1
    )
    info = _flatten_cfg(apumd_cfg.map["cfg_u2s"])
    sh = map_flt_apumd(
        u,
        torch.tensor(table, dtype=u.dtype, device=u.device),
        torch.tensor(table_grad, dtype=u.dtype, device=u.device),
        torch.tensor(info, dtype=u.dtype, device=u.device),
    )
    s = sh[:, :, 0].reshape(-1, 1)
    h = sh[:, :, 1].reshape(-1, 1)
    s = flt_apumd(s)
    h = flt_apumd(h)
    rxyz = flt_apumd(mul_flt_apumd(h, rij))
    r4 = torch.cat([s, rxyz], dim=1)
    return r4.reshape(-1, ndescrpt)


def filter_lower_R42GR_pt(inputs_i: torch.Tensor, type_i: int = 0) -> torch.Tensor:
    shape_i = inputs_i.shape
    m1 = apumd_cfg.dscp["M1"]
    x = flt_apumd(inputs_i.reshape(-1, 4))
    x1, x2 = copy_flt_apumd(x)
    s = x1[:, 0:1]
    table = torch.tensor(apumd_cfg.map["g"][type_i], dtype=s.dtype, device=s.device)
    table_grad = torch.tensor(
        apumd_cfg.map["g_grad"][type_i], dtype=s.dtype, device=s.device
    )
    info = torch.tensor(
        _flatten_cfg(apumd_cfg.map["cfg_s2g"]), dtype=s.dtype, device=s.device
    )
    g = map_flt_apumd(s, table, table_grad, info)
    g = flt_apumd(g).reshape(-1, shape_i[1] // 4, m1)
    x2 = x2.reshape(-1, shape_i[1] // 4, 4)
    return matmul_flt2fix_apumd(x2.transpose(1, 2), g, 23)


class DescriptorTables(NamedTuple):
    dscp: dict
    nbit: dict
    map: dict


def filter_GR2D_pt(
    xyz_scatter_1: torch.Tensor, *, tables: DescriptorTables | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = apumd_cfg if tables is None else tables
    nix = cfg.dscp["NIX"]
    m1 = cfg.dscp["M1"]
    m2 = cfg.dscp["M2"]
    nbit_data_fl = cfg.nbit["NBIT_FIXD_FL"]
    gr = flt_apumd((xyz_scatter_1.reshape(-1, 4 * m1)) * (1.0 / nix)).reshape(-1, 4, m1)
    qmat = gr[:, 1:4, :].transpose(1, 2)
    res = matmul_flt_apumd(gr.transpose(1, 2), gr, 16, 16).reshape(-1, m1 * m1)
    index_subset = []
    for ii in range(m1):
        for jj in range(ii, ii + m2):
            index_subset.append((ii * m1) + (jj % m1))
    idx = torch.tensor(index_subset, dtype=torch.long, device=res.device)
    res = res.index_select(1, idx)
    res = flt_apumd(res)
    res = quantize_apumd(res, 0, nbit_data_fl, nbit_data_fl, -1)
    _dump_npz_once(
        "level3_filter_gr2d",
        xyz_scatter_1=xyz_scatter_1,
        gr=gr,
        qmat=qmat,
        res=res,
    )
    return res, qmat
