# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD model and parameter guards (torch free).

The PT APUMD entrypoints and the PT Trainer share the rules implemented here so
that a given input is rejected (or accepted) in exactly the same way everywhere.
The rules mirror the TF reference:

* ``deepmd/tf/apumd/utils/config.py::apumd_jdata2verion`` - the five supported
  ``(max_nnei, fea_size, net_size)`` combinations of ``version=1``.
* ``deepmd/tf/apumd/utils/config.py::get_model_jdata`` - ``se_atten`` descriptor
  with ``sel == max_nnei``, ``axis_neuron == 4`` and ``attn_layer == 0``.
* ``deepmd/tf/apumd/data/data.py::jdata_deepmd_input_tmp`` - the descriptor is
  activated with ``tanh`` and the fitting net with ``tanh4``.

Nothing in this module may import torch: it is used before the model is built.
"""

from __future__ import annotations

import copy
import json
from collections.abc import (
    Mapping,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.utils.argcheck_apumd import (
    ZBL_MODEL_KEYS,
    validate_apumd_target_type_map,
)

APUMD_DESCRIPTOR_TYPE = "se_atten"
APUMD_DESCRIPTOR_ACTIVATION = "tanh"
APUMD_FITTING_ACTIVATION = "tanh4"
APUMD_AXIS_NEURON = 4
APUMD_ATTN_LAYER = 0

#: Only ``version=1`` (the ``se_atten`` CNN of the FPGA device pack) is implemented.
APUMD_SUPPORTED_VERSION = 1

#: ``(max_nnei, fea_size, net_size) -> sub_version``, see TF ``apumd_jdata2verion``.
APUMD_VERSION_COMBOS: dict[tuple[int, int, int], int] = {
    (128, 32, 128): 1,
    (256, 32, 128): 2,
    (128, 64, 256): 3,
    (256, 64, 256): 4,
    (128, 64, 128): 5,
}

_DEFAULT_MAX_NNEI = 128
_DEFAULT_FEA_SIZE = 32
_DEFAULT_NET_SIZE = 128


def apumd_sub_version(max_nnei: int, fea_size: int, net_size: int) -> int:
    """Return the ``sub_version`` of a supported APUMD network size.

    Raises
    ------
    ValueError
        If the combination is not one of the five supported version 1 sizes.
    """
    combo = (int(max_nnei), int(fea_size), int(net_size))
    if combo not in APUMD_VERSION_COMBOS:
        supported = ", ".join(
            f"(max_nnei={m}, fea_size={f}, net_size={n})"
            for m, f, n in sorted(APUMD_VERSION_COMBOS)
        )
        raise ValueError(
            "Unsupported APUMD model size: "
            f"max_nnei={combo[0]}, fea_size={combo[1]}, net_size={combo[2]}. "
            f"Supported sizes (version 1) are: {supported}."
        )
    return APUMD_VERSION_COMBOS[combo]


def _as_sel_int(sel: Any) -> int:
    if isinstance(sel, int | float):
        return int(sel)
    return int(sum(sel))


def check_apumd_block(apumd: Mapping[str, Any]) -> None:
    """Validate the ``apumd`` block of an input script.

    Unlike the removed ``_sanitize_apumd_params`` nothing is silently clamped:
    every unsupported setting raises a :class:`ValueError` naming the offending
    parameter, so the resulting device pack is always the one the user asked for.

    Raises
    ------
    ValueError
        If the version, the network size or a legacy structural parameter
        (``sel`` / ``type_one_side``) conflicts with the APUMD rules.
    """
    version = int(apumd.get("version", APUMD_SUPPORTED_VERSION))
    if version != APUMD_SUPPORTED_VERSION:
        raise ValueError(
            f"APUMD version {version} is not supported by the PyTorch backend; "
            f"only version {APUMD_SUPPORTED_VERSION} (se_atten CNN) is implemented."
        )
    max_nnei = int(apumd.get("max_nnei", _DEFAULT_MAX_NNEI))
    apumd_sub_version(
        max_nnei,
        int(apumd.get("fea_size", _DEFAULT_FEA_SIZE)),
        int(apumd.get("net_size", _DEFAULT_NET_SIZE)),
    )
    if "sel" in apumd:
        sel = _as_sel_int(apumd["sel"])
        if sel != max_nnei:
            raise ValueError(
                f"apumd.sel={apumd['sel']} conflicts with max_nnei={max_nnei}: the "
                "APUMD descriptor always uses sel=max_nnei. Remove apumd.sel or set "
                "it to max_nnei."
            )
    if "type_one_side" in apumd and not apumd["type_one_side"]:
        raise ValueError(
            "APUMD requires descriptor.type_one_side=True; apumd.type_one_side="
            f"{apumd['type_one_side']} is not supported."
        )
    numb_fparam = int(apumd.get("numb_fparam", 0))
    if numb_fparam < 0:
        raise ValueError(f"apumd.numb_fparam must be >= 0, got {numb_fparam}.")
    if "type_map" in apumd:
        validate_apumd_target_type_map(
            apumd["type_map"] if isinstance(apumd["type_map"], list | tuple) else None
        )


def check_user_model(
    model: Mapping[str, Any],
    *,
    target_type_map: list[str] | tuple[str, ...] | None = None,
) -> None:
    """Reject user ``model.*`` entries that conflict with the APUMD rules.

    Only the ``apumd`` block is authoritative (``model.*`` is ignored apart from
    ``type_map``), so a user must not silently ask for a structure the device
    pack cannot represent - e.g. ``se_atten_v2``, a ``silu`` activation or a
    two-sided descriptor.

    Raises
    ------
    ValueError
        Listing every conflicting entry.
    """
    dscp = model.get("descriptor") or {}
    fitn = model.get("fitting_net") or {}
    validate_apumd_target_type_map(target_type_map or model.get("type_map"))
    problems: list[str] = []

    if model.get("type") not in (None, "standard"):
        problems.append(
            f"model.type={model['type']!r} (only the energy model 'standard' is "
            "supported)"
        )
    dscp_type = dscp.get("type")
    if dscp_type is not None and dscp_type != APUMD_DESCRIPTOR_TYPE:
        problems.append(
            f"model.descriptor.type={dscp_type!r} "
            f"(APUMD only supports {APUMD_DESCRIPTOR_TYPE!r}; se_atten_v2 and "
            "other descriptors are not implemented)"
        )
    dscp_act = dscp.get("activation_function")
    if dscp_act is not None and dscp_act != APUMD_DESCRIPTOR_ACTIVATION:
        problems.append(
            f"model.descriptor.activation_function={dscp_act!r} "
            f"(the APUMD descriptor is always {APUMD_DESCRIPTOR_ACTIVATION!r})"
        )
    if dscp.get("type_one_side") is not None and not dscp["type_one_side"]:
        problems.append(
            "model.descriptor.type_one_side=False (the APUMD descriptor is always "
            "one-sided)"
        )
    if (
        dscp.get("axis_neuron") is not None
        and int(dscp["axis_neuron"]) != APUMD_AXIS_NEURON
    ):
        problems.append(
            f"model.descriptor.axis_neuron={dscp['axis_neuron']} "
            f"(the APUMD descriptor is always {APUMD_AXIS_NEURON})"
        )
    if (
        dscp.get("attn_layer") is not None
        and int(dscp["attn_layer"]) != APUMD_ATTN_LAYER
    ):
        problems.append(
            f"model.descriptor.attn_layer={dscp['attn_layer']} "
            f"(the APUMD descriptor is always {APUMD_ATTN_LAYER})"
        )
    if dscp.get("resnet_dt"):
        problems.append("model.descriptor.resnet_dt=True (APUMD uses resnet_dt=False)")
    fitn_act = fitn.get("activation_function")
    if fitn_act is not None and fitn_act not in (
        APUMD_FITTING_ACTIVATION,
        APUMD_DESCRIPTOR_ACTIVATION,
    ):
        problems.append(
            f"model.fitting_net.activation_function={fitn_act!r} "
            f"(the APUMD fitting net is always {APUMD_FITTING_ACTIVATION!r})"
        )
    if fitn.get("resnet_dt"):
        problems.append("model.fitting_net.resnet_dt=True (APUMD uses resnet_dt=False)")

    if problems:
        raise ValueError(
            "The input cannot be used for APUMD training:\n  - "
            + "\n  - ".join(problems)
            + "\nThe 'apumd' block is authoritative and the model is derived from "
            "it; remove these entries or use the APUMD model structure."
        )


def finalize_apumd_model(
    model: Mapping[str, Any],
    *,
    max_nnei: int,
    type_map: list[str] | None = None,
) -> dict[str, Any]:
    """Return ``model`` with the TF APUMD model rules applied.

    ``ApumdConfig.get_model_jdata`` is the source of the derivation, but the
    TF semantics (``sel=max_nnei``, ``axis_neuron=4``, ``attn_layer=0``,
    ``tanh``/``tanh4`` activations, one-sided descriptor) are enforced here as
    well so that the value handed to the Trainer is authoritative even if a
    template default changes.
    """
    validate_apumd_target_type_map(type_map)
    out = copy.deepcopy(dict(model))
    dscp = dict(out.get("descriptor") or {})
    fitn = dict(out.get("fitting_net") or {})

    # TF uses ``stripped_type_embedding``/``smooth_type_embdding`` (sic); the PT
    # descriptor spells them ``tebd_input_mode``/``smooth_type_embedding``.
    if dscp.pop("stripped_type_embedding", None):
        dscp.setdefault("tebd_input_mode", "strip")
    if dscp.pop("smooth_type_embdding", None):
        dscp.setdefault("smooth_type_embedding", True)

    dscp["type"] = APUMD_DESCRIPTOR_TYPE
    dscp["sel"] = int(max_nnei)
    dscp["type_one_side"] = True
    dscp["axis_neuron"] = APUMD_AXIS_NEURON
    dscp["attn_layer"] = APUMD_ATTN_LAYER
    dscp["activation_function"] = APUMD_DESCRIPTOR_ACTIVATION
    # TF forces a bias in the type-embedding layer as soon as APUMD is enabled
    # (``tf/utils/type_embed.py:191``), and the device package carries a trained
    # ``type_embed_net.bias_1``; without it mapt's t2g stage drops the whole
    # embedding net (``build_embedding_net`` breaks on ``b is None``).
    dscp["use_tebd_bias"] = True
    # Persist the APUMD-flavored build flags inside the model config: fresh
    # processes (DeepEval, pt compress, standalone mapt) rebuild the model from
    # the saved model_params, where the module-level ``apumd_cfg`` is disabled -
    # without these the rebuilt shapes differ (gr2d_idx [0] vs [m1*m2],
    # tebd_dim_input 8 vs 16) and load_state_dict fails.
    dscp["apumd_enable"] = True
    dscp["apumd_two_side_strip"] = True
    fitn["activation_function"] = APUMD_FITTING_ACTIVATION
    fitn["resnet_dt"] = False

    out["descriptor"] = dscp
    out["fitting_net"] = fitn
    if type_map:
        out["type_map"] = list(type_map)
    return out


def validate_apumd_model(
    model: Mapping[str, Any],
    *,
    max_nnei: int | None = None,
    allow_fitting_tanh: bool = False,
) -> None:
    """Assert that a (normalized) model follows the APUMD rules.

    Parameters
    ----------
    model
        The ``model`` section of an input script.
    max_nnei
        When given, ``descriptor.sel`` must equal it.
    allow_fitting_tanh
        Accept the plain PT default ``tanh`` fitting activation, which
        ``pt/model/task/fitting.py`` upgrades to ``tanh4``.  Used by the Trainer,
        which may see an input that did not go through ``normalized_input``.

    Raises
    ------
    ValueError
        If the descriptor is not ``se_atten`` or an activation is unsupported.
    """
    dscp = model.get("descriptor") or {}
    fitn = model.get("fitting_net") or {}
    problems: list[str] = []

    validate_apumd_target_type_map(model.get("type_map"))

    if dscp.get("type") != APUMD_DESCRIPTOR_TYPE:
        problems.append(
            f"descriptor.type={dscp.get('type')!r} is not supported by APUMD; "
            f"only {APUMD_DESCRIPTOR_TYPE!r} (version 1) can be packed for the device"
        )
    dscp_act = dscp.get("activation_function", APUMD_DESCRIPTOR_ACTIVATION)
    if dscp_act != APUMD_DESCRIPTOR_ACTIVATION:
        problems.append(
            f"descriptor.activation_function={dscp_act!r}; the APUMD descriptor "
            f"uses {APUMD_DESCRIPTOR_ACTIVATION!r}"
        )
    if not dscp.get("type_one_side", True):
        problems.append("descriptor.type_one_side=False; APUMD is one-sided")
    if "axis_neuron" in dscp and int(dscp["axis_neuron"]) != APUMD_AXIS_NEURON:
        problems.append(
            f"descriptor.axis_neuron={dscp['axis_neuron']}; APUMD uses "
            f"{APUMD_AXIS_NEURON}"
        )
    if "attn_layer" in dscp and int(dscp["attn_layer"]) != APUMD_ATTN_LAYER:
        problems.append(
            f"descriptor.attn_layer={dscp['attn_layer']}; APUMD uses {APUMD_ATTN_LAYER}"
        )
    if max_nnei is not None and "sel" in dscp:
        sel = _as_sel_int(dscp["sel"])
        if sel != int(max_nnei):
            problems.append(
                f"descriptor.sel={dscp['sel']}; APUMD uses sel=max_nnei={max_nnei}"
            )
    allowed_fitn = (APUMD_FITTING_ACTIVATION,)
    if allow_fitting_tanh:
        allowed_fitn += (APUMD_DESCRIPTOR_ACTIVATION,)
    fitn_act = fitn.get("activation_function", APUMD_DESCRIPTOR_ACTIVATION)
    if fitn_act not in allowed_fitn:
        problems.append(
            f"fitting_net.activation_function={fitn_act!r}; APUMD uses "
            f"{APUMD_FITTING_ACTIVATION!r}"
        )
    if fitn.get("resnet_dt"):
        problems.append("fitting_net.resnet_dt=True; APUMD uses resnet_dt=False")

    if problems:
        raise ValueError("APUMD model check failed:\n  - " + "\n  - ".join(problems))


def _canonical(obj: Any) -> Any:
    """Convert numpy scalars/arrays to plain python for comparison and dumping."""
    if isinstance(obj, Mapping):
        return {str(k): _canonical(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_canonical(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_canonical(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, str | int | float | bool) or obj is None:
        return obj
    return repr(obj)


def config_fingerprint(config: Any) -> str:
    """Canonical JSON text of an APUMD config, insensitive to key order/dtypes."""
    return json.dumps(_canonical(config), sort_keys=True)


def config_snapshot(config: Any) -> dict[str, Any]:
    """Plain-python deep copy of a config, safe to compare and diff."""
    if not config:
        return {}
    return _canonical(config)


def _flatten(obj: Any, prefix: str, out: dict[str, Any]) -> None:
    if isinstance(obj, Mapping):
        for key in obj:
            _flatten(obj[key], f"{prefix}.{key}" if prefix else str(key), out)
        if not obj:
            out[prefix] = {}
        return
    out[prefix] = obj


def config_diff(config_a: Any, config_b: Any, *, limit: int = 8) -> list[str]:
    """Return human readable ``path: a != b`` entries of two configs (bounded)."""
    flat_a: dict[str, Any] = {}
    flat_b: dict[str, Any] = {}
    _flatten(_canonical(config_a), "", flat_a)
    _flatten(_canonical(config_b), "", flat_b)
    diffs = [
        f"{key}: {flat_a.get(key, '<missing>')!r} != {flat_b.get(key, '<missing>')!r}"
        for key in sorted(set(flat_a) | set(flat_b))
        if flat_a.get(key, "<missing>") != flat_b.get(key, "<missing>")
    ]
    if len(diffs) > limit:
        diffs = [*diffs[:limit], f"... and {len(diffs) - limit} more difference(s)"]
    return diffs


__all__ = [
    "APUMD_ATTN_LAYER",
    "APUMD_AXIS_NEURON",
    "APUMD_DESCRIPTOR_ACTIVATION",
    "APUMD_DESCRIPTOR_TYPE",
    "APUMD_FITTING_ACTIVATION",
    "APUMD_SUPPORTED_VERSION",
    "APUMD_VERSION_COMBOS",
    "ZBL_MODEL_KEYS",
    "apumd_sub_version",
    "check_apumd_block",
    "check_user_model",
    "config_diff",
    "config_fingerprint",
    "config_snapshot",
    "finalize_apumd_model",
    "validate_apumd_model",
]
