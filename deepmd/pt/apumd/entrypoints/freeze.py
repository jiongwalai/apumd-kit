# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import annotations

import logging
import re
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.fio import (
    FioDic,
)
from deepmd.pt.apumd.utils.guard import (
    apumd_sub_version,
    validate_apumd_model,
)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
        Sized,
    )

    import torch

log = logging.getLogger(__name__)


def _nlayer(value: int | str | None, neuron: Sized, default_offset: int = 0) -> int:
    """Resolve an ``nlayer_fea`` / ``nlayer_fit`` entry to an ``int``.

    The raw config templates carry the symbolic definitions ``"len(neuron)"``
    and ``"len(neuron)+1"``; ``init_dscp`` / ``init_fitn`` replace them with the
    same integer, but a weight export that runs before the config was built
    still sees the symbolic form.
    """
    if isinstance(value, str) and value.startswith("len(neuron)"):
        return len(neuron) + (1 if value.endswith("+1") else 0)
    return int(value) if value else len(neuron) + default_offset


def convert_pt_name_to_apumd(name: str) -> str | None:
    norm = name.replace("/", ".")
    # Descriptor statistics
    if "bias_atom_e" in name:
        return "fitting_attr.t_bias_atom_e"
    if norm.endswith(".fparam_avg"):
        return "fitting_attr.t_fparam_avg"
    if norm.endswith(".fparam_inv_std"):
        return "fitting_attr.t_fparam_istd"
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
        nlayer_fit = _nlayer(
            apumd_cfg.fitn.get("nlayer_fit"),
            apumd_cfg.fitn.get("neuron", []),
            default_offset=1,
        )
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


def required_weight_keys(dic: dict | None = None) -> list[str]:
    """Return the APUMD weight key set TF expects for the current config."""
    keys = ["descrpt_attr.t_avg", "descrpt_attr.t_std", "train_attr.min_nbor_dist"]
    nlayer_fea = _nlayer(
        apumd_cfg.dscp.get("nlayer_fea"), apumd_cfg.dscp.get("neuron", [])
    )
    for ll in range(1, nlayer_fea + 1):
        keys += [f"filter_type_all.matrix_{ll}", f"filter_type_all.bias_{ll}"]
    if apumd_cfg.version >= 1:
        keys += ["type_embed_net.matrix_1", "type_embed_net.bias_1"]
        if apumd_cfg.numb_fparam:
            keys += [
                "fitting_attr.t_fparam_avg",
                "fitting_attr.t_fparam_istd",
                "layer_0.fweight",
            ]
        # The two side type embedding input only exists with type embedding.
        if dic is None or "type_embed_net.matrix_1" in dic:
            keys += [
                "filter_type_all.matrix_1_two_side_ebd",
                "filter_type_all.bias_1_two_side_ebd",
            ]
    nlayer_fit = _nlayer(
        apumd_cfg.fitn.get("nlayer_fit"),
        apumd_cfg.fitn.get("neuron", []),
        default_offset=1,
    )
    for ll in range(max(nlayer_fit - 1, 0)):
        keys += [f"layer_{ll}.matrix", f"layer_{ll}.bias"]
    keys += ["final_layer.matrix", "final_layer.bias"]
    return keys


def check_weight_keys(dic: dict, strict: bool = False) -> list[str]:
    """Check an exported weight dict against the APUMD (TF) key set.

    A key counts as present when it exists verbatim or with the ``_1`` suffix
    TF uses for the first layer (``layer_0.matrix`` vs ``layer_0.matrix_1``).
    The ``filter_type_all.*`` aliases emitted by :func:`convert_pt_name_to_apumd`
    are therefore accepted automatically.

    Returns the sorted list of missing keys; raises ``RuntimeError`` when
    ``strict`` is set and something is missing.
    """
    missing = sorted(
        k for k in required_weight_keys(dic) if k not in dic and f"{k}_1" not in dic
    )
    if missing and strict:
        raise RuntimeError(
            "APUMD weight export is missing required keys: " + ", ".join(missing)
        )
    return missing


def _dp_state_from_zbl(state: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the DP branch with the energy offset outside the switch."""
    dp_state = {
        k.replace("atomic_model.models.0.", "atomic_model."): v
        for k, v in state.items()
        if "atomic_model.models.0." in k
        or k == "_extra_state"
        or k.rsplit(".", 1)[-1] in ("min_nbor_dist", "_min_nbor_dist")
    }
    # The composite adds its own output statistics after mixing the two
    # branches. At full DP weight both offsets contribute to the energy.
    for key, bias in state.items():
        if key.endswith("atomic_model.out_bias"):
            dp_state[key] = dp_state[key] + bias if key in dp_state else bias
    return dp_state


def attach_bias_atom_e(state: dict[str, Any], dic: dict) -> None:
    """Combine the fitting and atomic offsets added by an energy model."""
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
        # The fitting buffer is [ntypes, 1]. Flatten before adding so
        # NumPy cannot broadcast two per-type vectors to a square matrix.
        fitting = dic.get("fitting_attr.t_bias_atom_e")
        if fitting is not None:
            _ob = _ob + np.asarray(fitting).reshape(_ob.shape)
        dic["fitting_attr.t_bias_atom_e"] = _ob
        dic["t_bias_atom_e"] = _ob
    elif "fitting_attr.t_bias_atom_e" in dic:
        dic["t_bias_atom_e"] = dic["fitting_attr.t_bias_atom_e"]


def apply_v1_tweight_compat(dic: dict) -> None:
    """Split the PT and PT-Expt fitting input into APUMD v1 weights.

    Both backends append frame parameters after the descriptor's type
    embedding. Split from the end so frame rows never enter the type table.
    """
    if apumd_cfg.version != 1 or "layer_0.matrix" not in dic:
        return
    mat = dic["layer_0.matrix"]
    nf = 0
    if "layer_0.fweight" not in dic:
        nf = apumd_cfg.numb_fparam
        if not nf and "fitting_attr.t_fparam_avg" in dic:
            # A model can be exported directly without initializing the trainer.
            nf = dic["fitting_attr.t_fparam_avg"].size
    ntavc = 0
    if "layer_0.tweight" not in dic:
        ntavc = int(apumd_cfg.fitn.get("NTAVC", 0))
        if ntavc == 0:
            ntavc = int(apumd_cfg.dscp.get("tebd_dim", 0)) or 8
    nd = mat.shape[0] - ntavc - nf
    if nf and nd <= 0:
        raise ValueError("APUMD fitting matrix has too few rows for frame parameters")
    if nd > 0 and (nf or ntavc):
        if nf:
            dic["layer_0.fweight"] = mat[nd + ntavc :, :].copy()
        if ntavc:
            dic["layer_0.tweight"] = mat[nd : nd + ntavc, :].copy()
        dic["layer_0.matrix"] = mat[:nd, :].copy()


def apply_v1_two_side_ebd_compat(dic: dict) -> None:
    """Align filter weights with the TF two-side-embedding conventions.

    In "concat" mode, PT stores ``[s | type_emb]`` concatenated as
    ``(1+tebd_dim, N)`` while TF stores them separately as ``matrix_1``
    ``(1, N)`` and ``matrix_1_two_side_ebd`` ``(2*tebd_dim, N)``.

    In "strip" mode with ``type_one_side=True``, PT's filter_layers_strip
    produces ``matrix_1_two_side_ebd`` with shape ``(tebd_dim, N)`` since the
    strip network only takes ``nei_type_embedding`` as input.  TF always uses
    the two-side input ``[nei_tebd, center_tebd] = (2*tebd_dim, N)``.  The PT
    weight is zero-padded to the TF convention so that mapt/wrap produce
    identical results.
    """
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


def attach_min_nbor_dist(
    model: Any | None,
    dic: dict[str, np.ndarray],
    state: dict[str, Any] | None = None,
) -> None:
    """Ensure ``train_attr.min_nbor_dist`` is present in the weight dict."""
    if "train_attr.min_nbor_dist" not in dic:
        min_dist_val = None
        if model is not None and hasattr(model, "get_min_nbor_dist"):
            min_dist_val = model.get_min_nbor_dist()
        if min_dist_val is None and model is not None:
            buf = getattr(model, "min_nbor_dist", None)
            if buf is None:
                # pt_expt registers the buffer under the private name
                buf = getattr(model, "_min_nbor_dist", None)
            if buf is not None:
                if hasattr(buf, "item"):
                    bi = float(buf.item())
                else:
                    bi = float(buf)
                if bi != -1.0:
                    min_dist_val = bi
        if min_dist_val is None and state is not None:
            candidates = [
                value
                for key, value in state.items()
                if key.endswith("min_nbor_dist")
                and not isinstance(key, tuple)
                and hasattr(value, "numel")
                and value.numel() == 1
            ]
            if candidates:
                value = float(candidates[0].item())
                if value != -1.0:
                    min_dist_val = value
        dic["train_attr.min_nbor_dist"] = np.array(
            float(min_dist_val or 0.0), dtype=np.float64
        )


def _configure_export_from_model_params(model_params: dict[str, Any]) -> None:
    """Initialize APUMD format state from a checkpoint's model definition."""
    descriptor = dict(model_params.get("descriptor") or {})
    fitting_net = dict(model_params.get("fitting_net") or {})
    validate_apumd_model(model_params)
    sel = descriptor.get("sel")
    if isinstance(sel, list | tuple):
        sel = int(sum(sel))
    fea_size = int((descriptor.get("neuron") or [])[-1])
    net_size = int((fitting_net.get("neuron") or [])[0])
    sub_version = apumd_sub_version(int(sel), fea_size, net_size)
    apumd_cfg.init_config_by_version(1, sub_version)
    apumd_cfg.enable = True
    apumd_cfg.numb_fparam = int(fitting_net.get("numb_fparam", 0))
    apumd_cfg.init_from_deepmd_input(deepcopy(model_params))
    type_map = model_params.get("type_map") or []
    if type_map:
        apumd_cfg.set_ntype(len(type_map))


def weight_dict_from_state(
    state: dict[str, Any],
    *,
    model: Any | None = None,
) -> dict[str, np.ndarray]:
    """Build the canonical APUMD weight dictionary from a model state."""
    if any("atomic_model.models.0." in k for k in state):
        state = _dp_state_from_zbl(state)
    dic: dict[str, np.ndarray] = {}
    for name, param in state.items():
        if not hasattr(param, "detach"):
            continue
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
    attach_bias_atom_e(state, dic)
    apply_v1_tweight_compat(dic)
    apply_v1_two_side_ebd_compat(dic)
    attach_min_nbor_dist(model, dic, state)
    return dic


def save_weight_pt_from_state(
    state: dict[str, Any],
    file_name: str = "apumd/weight.npy",
    *,
    model_params: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Save a canonical APUMD weight file from a checkpoint state dictionary."""
    if model_params is not None:
        _configure_export_from_model_params(model_params)
    dic = weight_dict_from_state(state)
    missing = check_weight_keys(dic)
    if missing:
        log.warning(
            "APUMD: weight export is missing %d required key(s): %s",
            len(missing),
            ", ".join(missing[:20]),
        )
    FioDic().save(file_name, dic)
    return dic


def save_weight_pt(model: torch.nn.Module, file_name: str = "apumd/weight.npy") -> dict:
    dic = weight_dict_from_state(model.state_dict(), model=model)
    missing = check_weight_keys(dic)
    if missing:
        log.warning(
            "APUMD: weight export is missing %d required key(s): %s",
            len(missing),
            ", ".join(missing[:20]),
        )
    FioDic().save(file_name, dic)
    return dic
