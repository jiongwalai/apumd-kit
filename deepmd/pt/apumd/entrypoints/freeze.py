# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import annotations

import re

import numpy as np
import torch

from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.fio import (
    FioDic,
)


def convert_pt_name_to_apumd(name: str) -> str | None:
    norm = name.replace("/", ".")
    # Descriptor statistics
    if "bias_atom_e" in name:
        return "fitting_attr.t_bias_atom_e"
    if ("descriptor" in norm) and (norm.endswith(".mean") or norm.endswith(".davg")):
        return "descrpt_attr.t_avg"
    if ("descriptor" in norm) and (norm.endswith(".stddev") or norm.endswith(".dstd")):
        return "descrpt_attr.t_std"
    # V1 type embedding network (TypeEmbedNetConsistent)
    m = re.search(
        r"type_embedding.*embedding_net\.layers\.(\d+)\.(matrix|bias|idt)$", norm
    )
    if m is not None:
        ll = int(m.group(1)) + 1
        what = m.group(2)
        return f"type_embed_net.{what}_{ll}"
    # Descriptor strip embedding networks (se_atten strip mode -> two_side_ebd)
    m = re.search(
        r"descriptor.*filter_layers_strip\.networks\.(\d+)\.layers\.(\d+)\.(matrix|bias|idt)$",
        norm,
    )
    if m is not None:
        ll = int(m.group(2)) + 1
        what = m.group(3)
        if what == "idt":
            return f"filter_type_all.idt_{ll}_two_side_ebd"
        return f"filter_type_all.{what}_{ll}_two_side_ebd"
    # Descriptor embedding networks
    m = re.search(
        r"descriptor.*filter_layers\.networks\.(\d+)\.layers\.(\d+)\.(matrix|bias|idt)$",
        norm,
    )
    if m is not None:
        embedding_idx = int(m.group(1))
        ll = int(m.group(2)) + 1
        what = m.group(3)
        if what == "idt":
            if "two_side_ebd" in norm:
                return f"filter_type_all.idt_{ll}_two_side_ebd"
            return f"filter_type_all.idt_{ll}"
        if "two_side_ebd" in norm:
            return f"filter_type_all.{what}_{ll}_two_side_ebd"
        # v0 keeps per-type suffix; v1 is shared.
        if re.search(rf"networks\.{embedding_idx}\.", norm):
            return f"filter_type_all.{what}_{ll}_{embedding_idx}"
        return f"filter_type_all.{what}_{ll}"
    # Fitting network layers
    m = re.search(
        r"fitting.*filter_layers\.networks\.(\d+)\.layers\.(\d+)\.(matrix|bias|idt)$",
        norm,
    )
    if m is not None:
        type_i = int(m.group(1))
        ll = int(m.group(2))
        what = m.group(3)
        # Final layer index depends on fitting depth (v0/v1 may differ).
        nlayer_fit = int(apumd_cfg.fitn.get("nlayer_fit", 4))
        if ll >= nlayer_fit - 1:
            if type_i == 0:
                return f"final_layer.{what}"
            return f"final_layer_type_{type_i}.{what}"
        if type_i == 0:
            return f"layer_{ll}.{what}"
        return f"layer_{ll}_type_{type_i}.{what}"
    # V1 tweight in first layer
    m = re.search(r"fitting.*layer_0.*tweight$", norm)
    if m is not None:
        return "layer_0.tweight"
    # pass-through fallback for already aligned keys
    if any(
        norm.startswith(p)
        for p in (
            "descrpt_attr.",
            "type_embed_net.",
            "filter_type_all.",
            "layer_",
            "final_layer",
        )
    ):
        return norm
    return None


def save_weight_pt(model: torch.nn.Module, file_name: str = "apumd/weight.npy") -> dict:
    state = model.state_dict()
    dic: dict[str, np.ndarray] = {}
    for name, param in state.items():
        key = convert_pt_name_to_apumd(name)
        if key is not None:
            arr = param.detach().cpu().numpy()
            # Reshape descriptor statistics from (ntype, nnei, 4) -> (ntype, nnei*4)
            # to match TF weight format expected by mapt.py
            if key in ("descrpt_attr.t_avg", "descrpt_attr.t_std") and arr.ndim == 3:
                arr = arr.reshape(arr.shape[0], -1)
            dic[key] = arr
            # v1 shared filter weights may be emitted with and without explicit type suffix.
            m = re.match(r"filter_type_all\.(matrix|bias|idt)_(\d+)_0$", key)
            if m is not None:
                dic[f"filter_type_all.{m.group(1)}_{m.group(2)}"] = dic[key]
    # t_bias_atom_e: prefer atomic_model.out_bias (the real energy offset per type)
    # over fitting_net.bias_atom_e (which may be all-zeros in PT).
    _out_bias_key = None
    for _sn in state.keys():
        if "atomic_model.out_bias" in _sn and "out_bias" in _sn:
            _out_bias_key = _sn
            break
    if _out_bias_key is not None:
        _ob = state[_out_bias_key].detach().cpu().numpy()
        # out_bias shape: [n_out, ntypes, max_out_size]; energy is idx 0, size 1
        if _ob.ndim == 3:
            _ob = _ob[0, :, 0]  # [ntypes]
        elif _ob.ndim == 2:
            _ob = _ob[:, 0]
        dic["fitting_attr.t_bias_atom_e"] = _ob
        dic["t_bias_atom_e"] = _ob
    elif "fitting_attr.t_bias_atom_e" in dic:
        dic["t_bias_atom_e"] = dic["fitting_attr.t_bias_atom_e"]
    # V1 compatibility: PT fitting layer_0 may store [descriptor_part | type_emb_part]
    # concatenated into a single matrix. TF stores them separately as layer_0.matrix_1
    # (descriptor part) and layer_0.tweight (type_emb part).
    if (
        apumd_cfg.version == 1
        and "layer_0.tweight" not in dic
        and "layer_0.matrix" in dic
    ):
        ntavc = int(apumd_cfg.fitn.get("NTAVC", 0))
        if ntavc == 0:
            ntavc = int(apumd_cfg.dscp.get("tebd_dim", 0))
            if ntavc == 0 and apumd_cfg.version == 1:
                ntavc = 8
        mat = dic["layer_0.matrix"]
        if ntavc > 0 and mat.shape[0] > ntavc:
            nd = mat.shape[0] - ntavc
            dic["layer_0.tweight"] = mat[nd:, :].copy()
            dic["layer_0.matrix"] = mat[:nd, :].copy()
    # V1 compatibility: align PT filter weights with TF naming/shape conventions.
    #
    # In "concat" mode, PT stores [s | type_emb] concatenated as (1+tebd_dim, N)
    # while TF stores them separately as matrix_1 (1, N) and
    # matrix_1_two_side_ebd (2*tebd_dim, N).
    #
    # In "strip" mode with type_one_side=True, PT's filter_layers_strip produces
    # matrix_1_two_side_ebd with shape (tebd_dim, N) since the strip network
    # only takes nei_type_embedding as input.  TF always uses the two-side input
    # [nei_tebd, center_tebd] = (2*tebd_dim, N).  We zero-pad the PT weight to
    # match the TF convention so that mapt/wrap produce identical results.
    if apumd_cfg.version == 1 and "filter_type_all.matrix_1" in dic:
        tebd_dim = int(apumd_cfg.dscp.get("tebd_dim", 8))
        mat1 = dic["filter_type_all.matrix_1"]
        if mat1.shape[0] == 1 + tebd_dim:
            type_emb_part = mat1[1:, :].copy()  # (tebd_dim, N)
            n_out = mat1.shape[1]
            two_side_mat = np.zeros((2 * tebd_dim, n_out), dtype=mat1.dtype)
            two_side_mat[:tebd_dim, :] = type_emb_part
            dic["filter_type_all.matrix_1_two_side_ebd"] = two_side_mat
            dic["filter_type_all.matrix_1"] = mat1[:1, :].copy()
            if "filter_type_all.matrix_1_0" in dic:
                dic["filter_type_all.matrix_1_0"] = dic["filter_type_all.matrix_1"]
            if "filter_type_all.bias_1" in dic:
                dic["filter_type_all.bias_1_two_side_ebd"] = dic[
                    "filter_type_all.bias_1"
                ].copy()
    if apumd_cfg.version == 1:
        tebd_dim = int(apumd_cfg.dscp.get("tebd_dim", 8))
        tse_key = "filter_type_all.matrix_1_two_side_ebd"
        if tse_key in dic and dic[tse_key].shape[0] == tebd_dim:
            n_out = dic[tse_key].shape[1]
            padded = np.zeros((2 * tebd_dim, n_out), dtype=dic[tse_key].dtype)
            padded[:tebd_dim, :] = dic[tse_key]
            dic[tse_key] = padded
        for ll in range(2, 4):
            mk = f"filter_type_all.matrix_{ll}"
            bk = f"filter_type_all.bias_{ll}"
            ik = f"filter_type_all.idt_{ll}"
            if mk in dic and f"{mk}_two_side_ebd" not in dic:
                dic[f"{mk}_two_side_ebd"] = dic[mk].copy()
            if bk in dic and f"{bk}_two_side_ebd" not in dic:
                dic[f"{bk}_two_side_ebd"] = dic[bk].copy()
            if ik in dic and f"{ik}_two_side_ebd" not in dic:
                dic[f"{ik}_two_side_ebd"] = dic[ik].copy()
    if "train_attr.min_nbor_dist" not in dic:
        min_dist_val = None
        if hasattr(model, "get_min_nbor_dist"):
            min_dist_val = model.get_min_nbor_dist()
        if min_dist_val is None:
            buf = getattr(model, "min_nbor_dist", None)
            if buf is not None:
                if hasattr(buf, "item"):
                    bi = float(buf.item())
                else:
                    bi = float(buf)
                if bi != -1.0:
                    min_dist_val = bi
        dic["train_attr.min_nbor_dist"] = np.array(
            float(min_dist_val or 0.0), dtype=np.float64
        )
    FioDic().save(file_name, dic)
    return dic
