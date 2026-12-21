# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import json
import logging
import os
import re
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.pt.apumd.entrypoints.freeze import (
    _dp_state_from_zbl,
    save_weight_pt,
)
from deepmd.pt.apumd.entrypoints.mapt import (
    mapt,
)
from deepmd.pt.apumd.entrypoints.wrap import (
    wrap,
)
from deepmd.pt.apumd.utils.checkpoint import latest_checkpoint
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.dmin import (
    resolve_aligned_dmin,
)
from deepmd.pt.apumd.utils.fio import (
    FioDic,
)
from deepmd.pt.apumd.utils.guard import (
    ZBL_MODEL_KEYS,
    check_apumd_block,
    check_user_model,
    finalize_apumd_model,
    validate_apumd_model,
)
from deepmd.pt.train import (
    training as pt_training,
)
from deepmd.pt.train.wrapper import (
    ModelWrapper,
)
from deepmd.pt.utils.finetune_state import (
    load_finetune_state,
)
from deepmd.utils.argcheck_apumd import (
    validate_apumd_target_type_map,
)

log = logging.getLogger(__name__)


def pt_train(*args: Any, **kwargs: Any) -> Any:
    """Defer CLI imports until dispatch has completed."""
    from deepmd.pt.entrypoints.main import train

    return train(*args, **kwargs)


def _latest_ckpt_file(save_ckpt_prefix: str) -> str | None:
    """Resolve the trainer publication, then legacy PT checkpoint names."""
    return latest_checkpoint(save_ckpt_prefix, legacy=True)


def _save_weight_from_ckpt(
    model_config_json: str, ckpt_file: str, weight_file: str
) -> bool:
    if (not os.path.isfile(model_config_json)) or (not os.path.isfile(ckpt_file)):
        return False
    with open(model_config_json, encoding="utf-8") as fp:
        cfg = json.load(fp)
    # Initialize APUMD runtime config so freeze/save_weight can use version/fitn metadata.
    if "apumd" in cfg:
        apumd_cfg.init_from_jdata(cfg.get("apumd", {}))
        apumd_cfg.init_from_deepmd_input(cfg.get("model", {}))
    state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    state = state["model"] if "model" in state else state
    # ZBL composite (plan §14.3-Z4): the device pack carries the DP sub-model
    # only — the short-range table lives on the host side (LAMMPS pair_style).
    # Rewrite the composite keys (atomic_model.models.0.*) to the standard
    # layout and build a plain energy model for the export, so the existing
    # weight/mapt/wrap chain is reused unchanged.
    is_zbl = any("atomic_model.models.0." in k for k in state)
    model_cfg = copy.deepcopy(cfg["model"])
    if is_zbl:
        state = _dp_state_from_zbl(state)
        for zkey in ZBL_MODEL_KEYS:
            model_cfg.pop(zkey, None)
    with apumd_cfg.model_build():
        model = pt_training.get_model_for_wrapper(model_cfg)
    wrapper = ModelWrapper(model)
    wrapper.load_state_dict(state, strict=False)
    model_to_save = wrapper.model
    if isinstance(model_to_save, torch.nn.ModuleDict):
        model_to_save = model_to_save[next(iter(model_to_save.keys()))]
    save_weight_pt(model_to_save, weight_file)
    return True


def _validate_apumd_finetune(path: str | None) -> str | None:
    """Accept a DeePMD-kit checkpoint with model parameters as a fine-tune source.

    This deliberately accepts APUMD or ordinary DPA1-L0 ``.pt`` checkpoints,
    including checkpoints attached to a compiled PT2 package. The target type map is
    restricted to at most 31 elements by the APUMD model guard.
    """
    if not path:
        return None
    if not os.path.isfile(path):
        raise FileNotFoundError(f"--finetune file not found: {path}")
    suffix = os.path.splitext(path)[1].lower()
    if suffix in (".pth", ".pb"):
        raise ValueError(
            f"--finetune expects a DeePMD-kit .pt checkpoint (with model_params), "
            f"got {path}. TorchScript (.pth) and device packages (.pb) cannot "
            f"seed a finetune run."
        )
    if suffix not in (".pt", ".pt2"):
        raise ValueError(
            f"--finetune expects a .pt checkpoint or a .pt2 package with an "
            f"embedded fine-tuning state, got {path}."
        )
    load_finetune_state(path)
    return path


def _weight_kind(ckpt_file: str) -> str:
    """Classify a checkpoint as ``live`` or ``ema`` weights (B6.2)."""
    ema = re.search(r"(?:^|[._-])ema(?:[._-]|$)", os.path.basename(ckpt_file), re.I)
    return "ema" if ema else "live"


def _write_export_state(
    out_json: str,
    selected_checkpoint: str | None,
    completed_steps: int,
    weight_kind: str,
) -> None:
    """Deliver the selected checkpoint triple to ``apumd/out.json`` (B6.2).

    ``freeze``, ``weight``, ``mapt`` and ``wrap`` must all consume this single
    record instead of globbing for "newest" files on their own.

    The checkpoint triple is derived from the completed export state in
    ``out.json`` and the latest valid APUMD checkpoint fallback.
    """
    data = FioDic().load(out_json, {}) if os.path.isfile(out_json) else {}
    data["apumd_export"] = {
        "selected_checkpoint": (
            os.path.abspath(selected_checkpoint) if selected_checkpoint else None
        ),
        "completed_steps": int(completed_steps),
        "weight_kind": weight_kind,
    }
    FioDic().save(out_json, data)
    log.info(
        "APUMD: selected checkpoint %s (step=%d, weights=%s)",
        data["apumd_export"]["selected_checkpoint"],
        completed_steps,
        weight_kind,
    )


def _selected_checkpoint(
    out_json: str, save_ckpt_prefix: str
) -> tuple[str | None, int, str]:
    """Return ``(checkpoint, completed_steps, weight_kind)`` for the export chain.

    The Trainer record in ``out.json`` wins; a legacy run without it falls back
    to the newest ``<prefix>-*.pt`` file (previous behaviour).
    """
    if os.path.isfile(out_json):
        rec = FioDic().load(out_json, {}).get("apumd_export", {}) or {}
        selected = rec.get("selected_checkpoint")
        if selected and os.path.isfile(selected):
            return (
                selected,
                int(rec.get("completed_steps", 0) or 0),
                str(rec.get("weight_kind", _weight_kind(selected))),
            )
    ckpt = _latest_ckpt_file(save_ckpt_prefix)
    if ckpt is None:
        return None, 0, "live"
    return ckpt, _get_step_from_ckpt(ckpt), _weight_kind(ckpt)


def _require_model_pb(model_file: str) -> None:
    """Assert that the device package was actually produced."""
    if not os.path.isfile(model_file):
        raise RuntimeError(
            f"APUMD: expected device package {model_file} was not generated."
        )


def _should_run_s2(step: str, qnn_steps: int) -> bool:
    """Decide whether the QNN stage runs (blueprint B5).

    ``s2`` is only meaningful with optimizer steps: a zero step QNN must not
    produce ``config_qnn.npy`` nor touch the CNN device package.
    """
    return step in ("s2", "all") and int(qnn_steps or 0) > 0


def _aligned_dmin(
    weight: dict,
    rcut_smth: float,
    min_dist_from_data: float | None = None,
) -> tuple[float | None, str]:
    """Resolve ``dscp.dmin`` with the TF priority order (blueprint B8.1).

    TF ``check_switch_range`` (``deepmd/tf/apumd/descriptor/se_atten.py:34``)
    is spread over three places; together they mean:

    1. the ``train_attr/min_nbor_dist`` graph node, i.e. the statistics of the
       real training data, wins;
    2. otherwise ``weight["train_attr.min_nbor_dist"]``; a value ``< 1e-6`` is
       meaningless (every frozen TF graph stores 0) and falls back to
       ``rcut_smth``;
    3. if neither exists, ``dscp.dmin`` is left untouched.

    The PT backend has no TF graph, so the data statistics arrive through
    ``min_dist_from_data`` when a caller has them.

    Returns ``(dmin, source)``; ``dmin is None`` means "do not modify".
    """
    return resolve_aligned_dmin(weight, rcut_smth, min_dist_from_data)


def _update_config_from_weights(config_file: str, weight_file: str) -> None:
    """Write dmin/smin/smax of the exported CNN weights into ``config.npy``.

    TF does this in ``descriptor.build()`` via ``check_switch_range()``.  PT has
    to do it after CNN training, before the mapping table is built, so that
    ``config.npy`` matches the TF golden field by field (``dmin`` included).
    """
    from deepmd.pt.apumd.utils.weight import get_normalize

    # The apumd block must stay complete for the TF-semantics ApumdConfig
    # (fea_size/seed/numb_fparam are required there).
    apumd_jdata = {
        "enable": True,
        "config_file": config_file,
        "weight_file": weight_file,
        "map_file": "none",
        "version": apumd_cfg.version,
        "max_nnei": apumd_cfg.max_nnei,
        "net_size": apumd_cfg.net_size,
        "device": getattr(apumd_cfg, "device", "vu13p"),
        "restore_descriptor": False,
        "restore_fitting_net": False,
        "quantize_descriptor": False,
        "quantize_fitting_net": False,
    }
    for _key in ("fea_size", "seed", "numb_fparam"):
        if hasattr(apumd_cfg, _key):
            apumd_jdata[_key] = getattr(apumd_cfg, _key)
    apumd_cfg.init_from_jdata(apumd_jdata)

    # init_from_jdata re-derives dscp from the template, which resets
    # ``dscp.ntype`` to the template's None; restore the real type count from
    # dpin (mapt's t2g stage builds ``arange(ntype)`` from it, and a standalone
    # ``dp --pt mapt`` has no in-memory Trainer to set it).
    _ntype_map = apumd_cfg.dpin.get("type_map") or []
    if _ntype_map:
        apumd_cfg.set_ntype(len(_ntype_map))

    dmin, source = _aligned_dmin(
        apumd_cfg.weight, float(apumd_cfg.dscp.get("rcut_smth", 0.5))
    )
    if apumd_cfg.apply_min_nbor_dist(graph_value=dmin):
        log.info("APUMD: dmin=%.6f from %s", dmin, source)
    else:
        log.info(
            "APUMD: no min_nbor_dist available, keep dmin=%.6f",
            float(apumd_cfg.dscp.get("dmin", 0.0)),
        )

    davg, dstd = get_normalize(apumd_cfg.weight)
    if davg is not None and dstd is not None:
        apumd_cfg.get_s_range(davg, dstd)
        apumd_cfg.save(config_file)
        log.info(
            "APUMD: updated config smin=%.4f smax=%.4f dmin=%.4f",
            apumd_cfg.dscp.get("smin", -2),
            apumd_cfg.dscp.get("smax", 14),
            apumd_cfg.dscp.get("dmin", 0),
        )
    elif dmin is not None:
        apumd_cfg.save(config_file)


def _check_init_model_compat(model_cfg: dict, ckpt_file: str) -> None:
    """Validate init_model checkpoint compatibility with current model structure.

    Raises RuntimeError when missing/unexpected keys are detected to avoid silent
    partial restore in CNN->QNN handoff.
    """
    with apumd_cfg.model_build():
        model = pt_training.get_model_for_wrapper(model_cfg)
    wrapper = ModelWrapper(model)
    state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    state_dict = state["model"] if "model" in state else state
    incompat = wrapper.load_state_dict(state_dict, strict=False)
    missing = [k for k in incompat.missing_keys if k != "_extra_state"]
    unexpected = [k for k in incompat.unexpected_keys if k != "_extra_state"]
    if missing or unexpected:
        log.error(
            "Init-model compatibility check failed: missing=%d unexpected=%d",
            len(missing),
            len(unexpected),
        )
        if missing:
            log.error("Missing keys (first 20): %s", missing[:20])
        if unexpected:
            log.error("Unexpected keys (first 20): %s", unexpected[:20])
        raise RuntimeError(
            "CNN checkpoint is not fully compatible with current QNN model structure."
        )


def _resolve_qnn_policy(jdata: dict) -> dict:
    """Resolve unified QNN runtime policy from input.

    Supported optional keys in ``apumd``:
    - qnn_start_lr (float, omit to keep the training schedule)
    - qnn_stop_lr (float, default qnn_start_lr)
    - qnn_numb_steps (int, default 0)
    - qnn_use_step0 (bool, default False)
    - qnn_step0_lr (float, default 1e-20)
    - qnn_skip_neighbor_stat (bool, default True)
    """
    apumd = jdata.get("apumd", {})
    qnn_numb_steps = int(apumd.get("qnn_numb_steps", 0))
    qnn_use_step0 = bool(apumd.get("qnn_use_step0", False))
    qnn_step0_lr = float(apumd.get("qnn_step0_lr", 1e-20))
    qnn_skip_neighbor_stat = bool(apumd.get("qnn_skip_neighbor_stat", True))
    policy = {
        "qnn_numb_steps": qnn_numb_steps,
        "qnn_use_step0": qnn_use_step0,
        "qnn_step0_lr": qnn_step0_lr,
        "qnn_skip_neighbor_stat": qnn_skip_neighbor_stat,
    }
    # CNN normalization removes runtime-only keys from the APUMD block.
    if "qnn_start_lr" in apumd:
        start_lr = float(apumd["qnn_start_lr"])
        policy["qnn_start_lr"] = start_lr
        policy["qnn_stop_lr"] = float(apumd.get("qnn_stop_lr", start_lr))
    return policy


_APUMD_BLOCK_DEFAULTS = {
    "version": 1,
    "max_nnei": 128,
    "fea_size": 32,
    "net_size": 128,
    "seed": [1, 1],
    "numb_fparam": 0,
    "config_file": "none",
    "weight_file": "none",
    "map_file": "none",
    "enable": False,
    "restore_descriptor": False,
    "restore_fitting_net": False,
    "quantize_descriptor": False,
    "quantize_fitting_net": False,
}

#: Options of the ``apumd`` block consumed outside ``ApumdConfig``.
_APUMD_RUNTIME_KEYS = (
    "qnn_start_lr",
    "qnn_stop_lr",
    "qnn_numb_steps",
    "qnn_use_step0",
    "qnn_step0_lr",
    "qnn_skip_neighbor_stat",
    "enable_compile",
    "use_make_fx",
    "mod",
)

#: Artifact modes of the ``apumd.mod`` key.
_APUMD_MODES = ("cnn", "qnn")


def _resolve_mod(user_apumd: dict) -> str:
    """Resolve the ``apumd.mod`` artifact mode (default ``cnn``)."""
    mod = str(user_apumd.get("mod", "cnn") or "cnn").lower()
    if mod not in _APUMD_MODES:
        raise ValueError(f"apumd.mod must be one of {_APUMD_MODES}; got {mod!r}")
    return mod


def _merge_apumd_block(user_apumd: dict) -> dict:
    """Merge the user ``apumd`` block over the template defaults.

    Equivalent to the TF ``FioDic().update(user_apumd, template_apumd)``:
    only keys known to the template (or to the TF block) are taken over, so the
    block handed to ``ApumdConfig`` is always complete and schema valid.
    """
    from deepmd.pt.apumd.data.data import (
        jdata_deepmd_input,
    )

    block = copy.deepcopy(_APUMD_BLOCK_DEFAULTS)
    for key, val in (jdata_deepmd_input.get("apumd") or {}).items():
        block[key] = copy.deepcopy(val)
    for key, val in user_apumd.items():
        if key in block:
            block[key] = copy.deepcopy(val)
        elif key not in _APUMD_RUNTIME_KEYS:
            log.debug("APUMD: ignoring unknown apumd option %r", key)
    return block


# Plan §14.3-Z1: the short-range table keys a user may set in the ``model``
# block; they are merged into the derived APUMD model after the structural
# validation so ``get_model`` dispatches to ``get_zbl_model``.
# (canonical definition lives in deepmd.pt.apumd.utils.guard)


def normalized_input(input_file: str, path_cnn: str, config_cnn: str) -> dict:
    r"""Normalize a user input script into an APUMD CNN training input.

    TF equivalent: ``deepmd/tf/apumd/entrypoints/train.py:normalized_input``.
    Only the ``apumd`` block is authoritative: the model is re-derived by
    ``ApumdConfig`` from ``(max_nnei, fea_size, net_size)`` and the user
    ``model`` block is ignored apart from ``type_map``.
    """
    fio = FioDic()
    jdata = fio.load(input_file, {})
    user_model = dict(jdata.get("model") or {})
    user_apumd = dict(jdata.get("apumd") or {})

    # ``rcut``/``rcut_smth``/``type_map`` are read from the apumd block (TF
    # semantics) but are not part of the PT apumd schema: take them out before
    # the block is validated/consumed. An already-normalized input (the s1
    # ``apumd/out.json`` that s2 re-reads) carries them in the derived model
    # block instead, since normalization pops them from the apumd block.
    rcut = user_apumd.pop("rcut", None)
    rcut_smth = user_apumd.pop("rcut_smth", None)
    type_map = user_apumd.pop("type_map", None)
    if rcut is None:
        rcut = (user_model.get("descriptor") or {}).get("rcut")
    if rcut_smth is None:
        rcut_smth = (user_model.get("descriptor") or {}).get("rcut_smth")
    if rcut is None:
        raise ValueError(
            "APUMD input must define 'apumd.rcut': rcut/rcut_smth/type_map are "
            "read from the apumd block, as in the TF implementation."
        )
    if rcut_smth is None:
        rcut_smth = 0.5
        log.warning("APUMD: 'apumd.rcut_smth' not given, using 0.5")
    if not type_map:
        # ``type_map`` is the only user model entry that is still honoured.
        type_map = user_model.get("type_map") or []
    if not type_map:
        log.warning("APUMD: no type_map given (apumd.type_map/model.type_map)")
    validate_apumd_target_type_map(type_map)

    check_user_model(user_model, target_type_map=type_map)
    # ZBL (plan §14.3-Z1): keep ``model.type=standard`` and merge the short
    # -range table keys into the derived model so ``get_model`` dispatches to
    # ``get_zbl_model`` (standard + use_srtab branch).  The DP sub-model is
    # still the APUMD-contract descriptor/fitting; only the composite wrapper
    # changes.
    zbl_keys = {k: user_model.pop(k) for k in ZBL_MODEL_KEYS if k in user_model}
    ignored = sorted(key for key in user_model if key != "type_map")
    if ignored:
        log.warning(
            "APUMD: the model is derived from the apumd block; ignoring user "
            "model options: %s",
            ", ".join(ignored),
        )

    apumd_block = _merge_apumd_block(user_apumd)
    apumd_block["enable"] = True
    apumd_block["config_file"] = config_cnn
    check_apumd_block(apumd_block)

    max_nnei = int(apumd_block["max_nnei"])
    seed = list(apumd_block.get("seed") or [1, 1])
    apumd_cfg.init_from_jdata(apumd_block)
    # Minimal model stub: ApumdConfig derives the full model from it.
    jdata_model = {
        "descriptor": {
            "seed": int(seed[0]),
            "sel": max_nnei,
            "rcut": rcut,
            "rcut_smth": rcut_smth,
        },
        "fitting_net": {"seed": int(seed[1])},
        "type_map": list(type_map),
    }
    apumd_cfg.init_from_deepmd_input(jdata_model)
    apumd_cfg.init_train_mode("cnn")

    model_cfg = finalize_apumd_model(
        apumd_cfg.get_model_jdata(),
        max_nnei=max_nnei,
        type_map=type_map,
    )
    # B4: the model handed to the Trainer is always se_atten + tanh + tanh4.
    validate_apumd_model(model_cfg, max_nnei=max_nnei)
    if "use_srtab" in zbl_keys:
        # resolve the table path against the input file's directory
        tab = zbl_keys["use_srtab"]
        if not os.path.isabs(tab):
            tab = os.path.join(os.path.dirname(os.path.abspath(input_file)), tab)
        if not os.path.isfile(tab):
            raise FileNotFoundError(f"model.use_srtab table not found: {tab}")
        zbl_keys["use_srtab"] = tab
        rmin = float(zbl_keys.get("sw_rmin", 0.0))
        rmax = float(zbl_keys.get("sw_rmax", 0.0))
        if not (0 < rmin < rmax < rcut):
            raise ValueError(
                "ZBL switch must satisfy 0 < sw_rmin < sw_rmax < apumd.rcut; "
                f"got sw_rmin={rmin}, sw_rmax={rmax}, rcut={rcut}"
            )
        model_cfg.update(zbl_keys)
        log.info(
            "APUMD: ZBL composite model enabled (table %s, switch %.2f-%.2f A, "
            "smin_alpha %s)",
            zbl_keys["use_srtab"],
            rmin,
            rmax,
            zbl_keys.get("smin_alpha", 0.1),
        )
    jdata["model"] = model_cfg
    jdata["apumd"] = apumd_cfg.get_apumd_jdata()

    # training
    train_cfg = dict(jdata.get("training") or {})
    train_cfg["disp_file"] = os.path.join(
        path_cnn, os.path.basename(train_cfg.get("disp_file", "lcurve.out"))
    )
    train_cfg["save_ckpt"] = os.path.join(
        path_cnn, os.path.basename(train_cfg.get("save_ckpt", "model.ckpt"))
    )
    # PT trains with numb_steps; keep the TF/v1 name stop_batch as an alias.
    if "stop_batch" in train_cfg:
        train_cfg["numb_steps"] = train_cfg.pop("stop_batch")
    jdata["training"] = train_cfg
    return jdata


def normalized_input_qnn(
    jdata: dict,
    path_qnn: str,
    config_cnn: str,
    weight_cnn: str,
    map_cnn: str,
    qnn_policy: dict | None = None,
) -> dict:
    if qnn_policy is None:
        qnn_policy = _resolve_qnn_policy(jdata)
    jdata_apumd = jdata.get("apumd", {}).copy()
    jdata_apumd["enable"] = True
    jdata_apumd["version"] = apumd_cfg.version
    jdata_apumd["max_nnei"] = apumd_cfg.max_nnei
    jdata_apumd["config_file"] = config_cnn
    jdata_apumd["weight_file"] = weight_cnn
    jdata_apumd["map_file"] = map_cnn
    apumd_cfg.init_from_jdata(jdata_apumd)
    apumd_cfg.init_train_mode("qnn")
    jdata["apumd"] = apumd_cfg.get_apumd_jdata()
    # TF does NOT override learning_rate in normalized_input_qnn — it keeps
    # whatever the user supplied (typically start_lr=0.001).  We mirror that
    # behaviour: only override when the user explicitly sets qnn_start_lr.
    lr_cfg = jdata.get("learning_rate", {})
    if "qnn_start_lr" in qnn_policy:
        jdata["learning_rate"] = {
            "type": "exp",
            "start_lr": float(qnn_policy["qnn_start_lr"]),
            "stop_lr": float(qnn_policy.get("qnn_stop_lr", qnn_policy["qnn_start_lr"])),
            "decay_steps": int(lr_cfg.get("decay_steps", 2500)),
        }
    # else: keep lr_cfg from user input untouched (TF-aligned)
    train_cfg = jdata.get("training", {})
    disp_base = os.path.basename(train_cfg.get("disp_file", "lcurve.out"))
    ckpt_base = os.path.basename(train_cfg.get("save_ckpt", "model.ckpt"))
    disp_stem, disp_ext = os.path.splitext(disp_base)
    ckpt_stem, ckpt_ext = os.path.splitext(ckpt_base)
    train_cfg["disp_file"] = os.path.join(path_qnn, f"{disp_stem}_qnn{disp_ext}")
    train_cfg["save_ckpt"] = os.path.join(path_qnn, f"{ckpt_stem}_qnn{ckpt_ext}")
    # Unified TF/PT default QNN effective steps (overridable by apumd.qnn_numb_steps).
    train_cfg.pop("stop_batch", None)
    train_cfg["numb_steps"] = int(qnn_policy.get("qnn_numb_steps", 0))
    train_cfg["disp_freq"] = 1
    jdata["training"] = train_cfg
    return jdata


def _make_qnn_step0_input(
    jdata_qnn: dict, path_qnn: str, qnn_step0_lr: float = 0.0
) -> dict:
    """Build a no-update step0 evaluation input.

    We run one display/eval step with zero LR to obtain a TF-comparable
    initialization metric before real QNN optimization.
    """
    j0 = json.loads(json.dumps(jdata_qnn))
    j0["learning_rate"] = {
        "type": "exp",
        "start_lr": float(qnn_step0_lr),
        "stop_lr": float(qnn_step0_lr),
        "decay_steps": int(jdata_qnn.get("learning_rate", {}).get("decay_steps", 1)),
    }
    tr = j0.get("training", {})
    tr["numb_steps"] = 1
    tr["save_ckpt"] = os.path.join(path_qnn, "step0.ckpt")
    tr["disp_file"] = os.path.join(path_qnn, "lcurve.step0.out")
    j0["training"] = tr
    return j0


def _wait_for_file(
    path: str, timeout: float = 120.0, poll: float = 0.5, min_size: int = 1
) -> None:
    """Poll until *path* exists, has at least *min_size* bytes, and (for JSON)
    can be successfully parsed.  This guards against NFS caching delivering
    a partially-written file to worker nodes.
    """
    import time

    deadline = time.monotonic() + timeout
    while True:
        if os.path.isfile(path) and os.path.getsize(path) >= min_size:
            if path.endswith(".json"):
                try:
                    with open(path) as _fp:
                        json.load(_fp)
                    return
                except (json.JSONDecodeError, ValueError):
                    pass
            else:
                return
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for {path}")
        time.sleep(poll)


def _wait_for_json_field(
    path: str,
    keys: list[str],
    expected_value: object,
    timeout: float = 120.0,
    poll: float = 0.5,
) -> None:
    """Poll until a JSON file's nested field equals *expected_value*.

    This guards against stale NFS client caches returning a valid but
    outdated JSON file written by rank 0 in a previous attempt.
    """
    import time

    deadline = time.monotonic() + timeout
    while True:
        try:
            with open(path) as fp:
                d = json.load(fp)
            for k in keys:
                d = d[k]
            if d == expected_value:
                return
        except (KeyError, TypeError, ValueError):
            # Another rank may still be writing this JSON document. Use the
            # same deadline and polling interval as for a stale value.
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Timed out waiting for {path} field {'.'.join(keys)} == {expected_value}"
            )
        time.sleep(poll)


def _wait_for_npy(path: str, timeout: float = 120.0, poll: float = 1.0) -> None:
    """Poll until a .npy file can be successfully loaded (NFS-safe)."""
    import time

    deadline = time.monotonic() + timeout
    while True:
        if os.path.isfile(path):
            try:
                np.load(path, allow_pickle=True)
                return
            except (EOFError, ValueError, OSError):
                pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for loadable {path}")
        time.sleep(poll)


def _get_step_from_ckpt(ckpt_path: str) -> int:
    """Extract the step number from a checkpoint filename like model.ckpt-125000.pt."""
    m = re.search(r"-(\d+)\.pt$", ckpt_path)
    if m:
        return int(m.group(1))
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "model" in state:
        return int(
            state["model"].get("_extra_state", {}).get("train_infos", {}).get("step", 0)
        )
    return 0


def _resolve_multi_node_cfg(
    user_input: dict,
    world_size: int = 1,
) -> dict:
    """Parse multi_node_training config with defaults.

    Phase 1 uses linear LR scaling (LR * N, decay_steps / N) with warmup
    to accelerate convergence.  ``stop_lr`` for phase 1 is kept relatively
    high (default 1e-4) so the LR does not decay to near-zero before
    phase 2 takes over with a low-LR finetune.
    """
    mn = user_input.get("training", {}).get("multi_node_training", {})
    if not mn.get("enable", False):
        return {"enable": False}
    lr_cfg = user_input.get("learning_rate", {})
    train_cfg = user_input.get("training", {})
    start_lr = float(lr_cfg.get("start_lr", 1e-3))
    decay_steps = int(lr_cfg.get("decay_steps", 5000))
    total_steps = int(train_cfg.get("stop_batch", 0) or train_cfg.get("numb_steps", 0))
    N = max(world_size, 1)
    finetune_ratio = float(mn.get("finetune_ratio", 0.1))
    finetune_steps = int(total_steps * finetune_ratio)
    phase1_stop_lr = float(mn.get("phase1_stop_lr", 1e-4))
    finetune_decay_default = (
        max(1000, finetune_steps // 10) if finetune_steps > 0 else decay_steps
    )
    return {
        "enable": True,
        # Phase 1: linear LR scaling with warmup
        "phase1_start_lr": float(mn.get("phase1_start_lr", start_lr * N)),
        "phase1_stop_lr": phase1_stop_lr,
        "phase1_decay_steps": int(
            mn.get("phase1_decay_steps", max(1, decay_steps // N))
        ),
        "phase1_warmup_steps": int(
            mn.get(
                "phase1_warmup_steps",
                min(5000, max(1, total_steps // N - 1)),
            )
        ),
        # Phase 2: finetune (start_lr = phase1_stop_lr for smooth handoff)
        "finetune_ratio": finetune_ratio,
        "finetune_lr": float(mn.get("finetune_lr", phase1_stop_lr)),
        "finetune_stop_lr": float(mn.get("finetune_stop_lr", 1e-8)),
        "finetune_decay_steps": int(
            mn.get("finetune_decay_steps", finetune_decay_default)
        ),
    }


def _reinit_distributed() -> None:
    """Destroy and re-initialize the distributed process group between
    training phases.  ``pt_train`` will skip re-init if already active.
    """
    import gc

    from torch.distributed import (
        destroy_process_group,
        is_available,
        is_initialized,
    )

    from deepmd.pt.entrypoints.main import _init_training_process_group

    if is_available() and is_initialized():
        destroy_process_group()
    gc.collect()
    torch.cuda.empty_cache()

    _init_training_process_group()


def _prepare_qnn_on_primary(
    prepare: Callable[[], tuple[str | None, str]],
) -> tuple[str | None, str]:
    """Publish the selected checkpoint and map only after both inputs are ready."""
    if os.environ.get("LOCAL_RANK") is None:
        return prepare()

    import torch.distributed as dist

    # pt_train owns a separate process group for each pass. An existing
    # train_qnn.json may be left over from a previous run, so a file-exists
    # check cannot synchronize a restart.
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group(backend="gloo")
    try:
        message: list[Any] = [None, None]
        if dist.get_rank() == 0:
            try:
                message[0] = prepare()
            except Exception as exc:
                message[1] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(message, src=0)
        if message[1] is not None:
            raise RuntimeError(f"APUMD QNN preparation failed: {message[1]}")
        return message[0]
    finally:
        if owns_group:
            dist.destroy_process_group()


def _run_finetune_phase(
    *,
    input_cnn: str,
    config_cnn: str,
    out_cnn: str,
    latest_ckpt: str,
    finetune_steps: int,
    finetune_lr: float,
    finetune_stop_lr: float,
    finetune_decay_steps: int,
    rank: int,
    is_distributed: bool,
    user_input: dict,
    force_load: bool = False,
) -> None:
    """Run the finetune phase of multi-node training."""
    if rank == 0:
        existing = FioDic().load(input_cnn, {})
        existing["learning_rate"] = {
            "type": "exp",
            "start_lr": finetune_lr,
            "stop_lr": finetune_stop_lr,
            "decay_steps": finetune_decay_steps,
        }
        train_cfg = existing.get("training", {})
        train_cfg["numb_steps"] = finetune_steps
        train_cfg["warmup_steps"] = 0
        lcurve_base = os.path.basename(train_cfg.get("disp_file", "lcurve.out"))
        name, ext = os.path.splitext(lcurve_base)
        train_cfg["disp_file"] = os.path.join(
            os.path.dirname(train_cfg.get("disp_file", "apumd/lcurve.out")),
            f"{name}_finetune{ext}",
        )
        train_cfg.pop("multi_node_training", None)
        existing["training"] = train_cfg
        FioDic().save(input_cnn, existing)
        log.info(
            "Multi-node finetune: %d steps, LR=%.2e, saved to %s",
            finetune_steps,
            finetune_lr,
            input_cnn,
        )

    if is_distributed and rank != 0:
        _wait_for_file(input_cnn)

    _reinit_distributed()

    pt_train(
        input_file=input_cnn,
        init_model=latest_ckpt,
        restart=None,
        finetune=None,
        init_frz_model=None,
        model_branch="",
        skip_neighbor_stat=True,
        force_load=force_load,
        output=out_cnn,
    )


def _validate_apumd_params(user_input: dict) -> dict:
    """Validate the ``apumd`` block of the raw input; never modifies it.

    Replaces the former ``_sanitize_apumd_params``, which silently clamped
    unsupported hardware parameters and (because ``normalized_input`` re-reads
    the file) never reached the normalized input anyway.  Unsupported settings
    are reported with a :class:`ValueError` instead.
    """
    apumd = user_input.get("apumd") or {}
    if apumd:
        check_apumd_block(apumd)
        check_user_model(
            user_input.get("model") or {}, target_type_map=apumd.get("type_map")
        )
    return user_input


def train_apumd(
    *,
    INPUT: str,
    init_model: str | None,
    restart: str | None,
    init_frz_model: str | None = None,
    step: str = "all",
    skip_neighbor_stat: bool = False,
    finetune: str | None = None,
    export: str | None = None,
    pretrained_cache_dir: str | None = None,
    offline: bool = False,
    force_load: bool = False,
    **kwargs: Any,
) -> None:
    r"""Train an APUMD model and export the device package.

    Stage plan (blueprint B5 / B6 / B8):

    * ``s1`` = CNN train -> freeze -> weight export -> mapt -> wrap
    * ``s2`` = QNN config/train -> freeze -> weight -> wrap (overwrites the same
      ``apumd_out/model.pb``); only runs when QNN has steps, so a zero step QNN
      never produces ``config_qnn.npy``.
    * ``all`` (default) = ``s1`` and, when QNN has steps, ``s2``.
    """
    pt_training.validate_initialization_options(
        init_model, restart, finetune, init_frz_model
    )
    if step not in ("all", "s1", "s2"):
        raise ValueError(f"Unknown --step {step!r}; expected one of all/s1/s2.")
    if export not in (None, "all", "pt"):
        raise NotImplementedError(
            f"--export {export!r} is not available in the PT backend; "
            "use 'all' for the device package or 'pt' for dense TorchScript."
        )
    finetune = _validate_apumd_finetune(finetune)
    if finetune:
        log.info("APUMD: finetune from %s", finetune)
    if pretrained_cache_dir:
        raise NotImplementedError(
            "--pretrained-cache-dir is not implemented for the PT APUMD backend "
            f"(got {pretrained_cache_dir})."
        )
    if offline:
        log.info("APUMD: --offline set")

    rank = int(os.environ.get("RANK", 0))
    is_distributed = os.environ.get("LOCAL_RANK") is not None
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    user_input = FioDic().load(INPUT, {})
    user_input = _validate_apumd_params(user_input)
    mn_cfg = _resolve_multi_node_cfg(user_input, world_size)
    qnn_policy = _resolve_qnn_policy(user_input)
    enable_compile = bool(user_input.get("apumd", {}).get("enable_compile", False))
    use_make_fx = bool(user_input.get("apumd", {}).get("use_make_fx", False))
    if enable_compile or use_make_fx:
        # Fork-era knobs: the upstream PyTorch trainer no longer exposes a
        # compile/make_fx switch, so both are accepted for input compatibility
        # and ignored.
        log.warning(
            "APUMD: apumd.enable_compile/use_make_fx are deprecated upstream "
            "switches and are ignored by the PyTorch trainer."
        )
    path_out = "apumd"
    path_cnn = path_out
    os.makedirs(path_out, exist_ok=True)
    config_cnn = os.path.join(path_out, "config.npy")
    input_cnn = os.path.join(path_out, "train.json")
    weight_cnn = os.path.join(path_out, "weight.npy")
    map_cnn = os.path.join(path_out, "map.npy")
    model_cnn = os.path.join(path_out, "model.pb")
    out_cnn = os.path.join(path_out, "out.json")
    # The QNN stage is only meaningful with optimizer steps; gating here keeps
    # a zero step QNN from writing config_qnn.npy at all.
    qnn_steps = int(qnn_policy.get("qnn_numb_steps", 0) or 0)
    # ``apumd.mod: qnn`` selects the one-step TensorFlow-parity pipeline: a
    # single CNN training pass whose wrapped device package is already the
    # QNN encoding (wrap applies the NBIT weight/bias encoding
    # unconditionally), so s2 quantize fine-tuning is skipped entirely.
    mod = _resolve_mod(user_input.get("apumd", {}) or {})
    if mod == "qnn":
        if step == "s2":
            raise ValueError(
                "apumd.mod='qnn' is a one-step mode (s1 trains, wrap encodes "
                "the QNN device package); --step s2 has nothing to resume."
            )
        if qnn_steps > 0:
            log.warning(
                "APUMD: apumd.mod='qnn' runs one-step; ignoring "
                "qnn_numb_steps=%d (s2 quantize fine-tuning is skipped).",
                qnn_steps,
            )
        log.info(
            "APUMD: apumd.mod='qnn' — one-step QNN device package (TensorFlow parity)."
        )
    run_s2 = _should_run_s2(step, qnn_steps) and mod != "qnn"
    if step in ("s2", "all") and not run_s2:
        log.info(
            "APUMD: QNN numb_steps=0, skip s2 (no config_qnn.npy); "
            "the device package comes from the CNN path."
        )
    if step == "s2" and not os.path.isfile(config_cnn):
        log.warning(
            "APUMD: --step s2 expects the s1 artifacts of %s; run --step s1 or "
            "--step all first.",
            path_out,
        )
    if step in ("s1", "all"):
        frz_model_cnn = os.path.join(path_out, "frozen_model.pth")

        total_steps = int(
            user_input.get("training", {}).get("stop_batch", 0)
            or user_input.get("training", {}).get("numb_steps", 0)
        )
        finetune_steps = (
            int(total_steps * mn_cfg["finetune_ratio"]) if mn_cfg["enable"] else 0
        )

        if restart is not None and os.path.isfile(input_cnn):
            if mn_cfg["enable"]:
                phase1_steps = total_steps // world_size
                ckpt_step = _get_step_from_ckpt(restart)
                if ckpt_step >= phase1_steps:
                    log.info(
                        "Multi-node restart: phase 1 already done (ckpt step %d >= %d), "
                        "running finetune phase only.",
                        ckpt_step,
                        phase1_steps,
                    )
                    _run_finetune_phase(
                        input_cnn=input_cnn,
                        config_cnn=config_cnn,
                        out_cnn=out_cnn,
                        latest_ckpt=restart,
                        finetune_steps=finetune_steps,
                        finetune_lr=mn_cfg["finetune_lr"],
                        finetune_stop_lr=mn_cfg["finetune_stop_lr"],
                        finetune_decay_steps=mn_cfg["finetune_decay_steps"],
                        rank=rank,
                        is_distributed=is_distributed,
                        user_input=user_input,
                        force_load=force_load,
                    )
                else:
                    log.info(
                        "Multi-node restart: phase 1 not done (ckpt step %d < %d), "
                        "resuming phase 1.",
                        ckpt_step,
                        phase1_steps,
                    )
                    if rank == 0:
                        existing = FioDic().load(input_cnn, {})
                        existing["training"]["numb_steps"] = phase1_steps
                        existing["training"]["warmup_steps"] = mn_cfg[
                            "phase1_warmup_steps"
                        ]
                        existing["learning_rate"] = {
                            "type": "exp",
                            "start_lr": mn_cfg["phase1_start_lr"],
                            "stop_lr": mn_cfg["phase1_stop_lr"],
                            "decay_steps": mn_cfg["phase1_decay_steps"],
                        }
                        FioDic().save(input_cnn, existing)
                    if is_distributed and rank != 0:
                        _wait_for_file(input_cnn)
                    pt_train(
                        input_file=input_cnn,
                        init_model=None,
                        restart=restart,
                        finetune=None,
                        init_frz_model=None,
                        model_branch="",
                        skip_neighbor_stat=True,
                        force_load=force_load,
                        output=out_cnn,
                    )
                    latest_ckpt = (
                        _latest_ckpt_file(
                            FioDic().load(input_cnn, {})["training"]["save_ckpt"]
                        )
                        if rank == 0
                        else None
                    )
                    if is_distributed:
                        import torch.distributed as _dist

                        obj_list = [latest_ckpt]
                        _dist.broadcast_object_list(obj_list, src=0)
                        latest_ckpt = obj_list[0]
                    if latest_ckpt and finetune_steps > 0:
                        _run_finetune_phase(
                            input_cnn=input_cnn,
                            config_cnn=config_cnn,
                            out_cnn=out_cnn,
                            latest_ckpt=latest_ckpt,
                            finetune_steps=finetune_steps,
                            finetune_lr=mn_cfg["finetune_lr"],
                            finetune_stop_lr=mn_cfg["finetune_stop_lr"],
                            finetune_decay_steps=mn_cfg["finetune_decay_steps"],
                            rank=rank,
                            is_distributed=is_distributed,
                            user_input=user_input,
                        )
            else:
                # Original restart mode (no multi_node_training)
                if rank == 0:
                    existing = FioDic().load(input_cnn, {})
                    existing["learning_rate"] = user_input.get(
                        "learning_rate", existing.get("learning_rate", {})
                    )
                    train_cfg = existing.get("training", {})
                    user_train = user_input.get("training", {})
                    if "stop_batch" in user_train:
                        train_cfg["numb_steps"] = user_train["stop_batch"]
                    elif "numb_steps" in user_train:
                        train_cfg["numb_steps"] = user_train["numb_steps"]
                    for _k in ("warmup_steps", "disp_freq", "save_freq"):
                        if _k in user_train:
                            train_cfg[_k] = user_train[_k]
                    existing["training"] = train_cfg
                    FioDic().save(input_cnn, existing)
                    log.info(
                        "APUMD restart: updated LR/steps in %s",
                        input_cnn,
                    )
                if is_distributed and rank != 0:
                    _wait_for_file(input_cnn)
                    _wait_for_npy(config_cnn)
                pt_train(
                    input_file=input_cnn,
                    init_model=None,
                    restart=restart,
                    finetune=None,
                    init_frz_model=None,
                    model_branch="",
                    skip_neighbor_stat=True,
                    force_load=force_load,
                    output=out_cnn,
                )
        else:
            # Normal mode (first run): full normalized_input
            if rank == 0:
                jdata = normalized_input(INPUT, path_cnn, config_cnn)
                if mn_cfg["enable"]:
                    phase1_steps = total_steps // world_size
                    jdata["training"]["numb_steps"] = phase1_steps
                    jdata["training"]["warmup_steps"] = mn_cfg["phase1_warmup_steps"]
                    jdata["learning_rate"] = {
                        "type": "exp",
                        "start_lr": mn_cfg["phase1_start_lr"],
                        "stop_lr": mn_cfg["phase1_stop_lr"],
                        "decay_steps": mn_cfg["phase1_decay_steps"],
                    }
                    log.info(
                        "Multi-node training: phase 1 = %d steps "
                        "(LR=%.2e→%.2e, decay=%d, warmup=%d), "
                        "finetune = %d steps (LR=%.2e)",
                        phase1_steps,
                        mn_cfg["phase1_start_lr"],
                        mn_cfg["phase1_stop_lr"],
                        mn_cfg["phase1_decay_steps"],
                        mn_cfg["phase1_warmup_steps"],
                        finetune_steps,
                        mn_cfg["finetune_lr"],
                    )
                FioDic().save(input_cnn, jdata)
                apumd_cfg.save(config_cnn)

            if is_distributed and rank != 0:
                _wait_for_file(input_cnn)
                _wait_for_npy(config_cnn)
                if mn_cfg["enable"]:
                    _wait_for_json_field(
                        input_cnn,
                        ["training", "numb_steps"],
                        total_steps // world_size,
                    )

            pt_train(
                input_file=input_cnn,
                init_model=None if finetune else init_model,
                restart=restart,
                finetune=finetune,
                init_frz_model=init_frz_model,
                model_branch="",
                skip_neighbor_stat=skip_neighbor_stat,
                force_load=force_load,
                output=out_cnn,
            )

            if mn_cfg["enable"] and finetune_steps > 0:
                latest_ckpt = (
                    _latest_ckpt_file(
                        FioDic().load(input_cnn, {})["training"]["save_ckpt"]
                    )
                    if rank == 0
                    else None
                )
                if is_distributed:
                    import torch.distributed as _dist

                    if not (_dist.is_available() and _dist.is_initialized()):
                        _reinit_distributed()
                    obj_list = [latest_ckpt]
                    _dist.broadcast_object_list(obj_list, src=0)
                    latest_ckpt = obj_list[0]
                if latest_ckpt:
                    _run_finetune_phase(
                        input_cnn=input_cnn,
                        config_cnn=config_cnn,
                        out_cnn=out_cnn,
                        latest_ckpt=latest_ckpt,
                        finetune_steps=finetune_steps,
                        finetune_lr=mn_cfg["finetune_lr"],
                        finetune_stop_lr=mn_cfg["finetune_stop_lr"],
                        finetune_decay_steps=mn_cfg["finetune_decay_steps"],
                        rank=rank,
                        is_distributed=is_distributed,
                        user_input=user_input,
                        force_load=force_load,
                    )
                else:
                    log.warning(
                        "Multi-node training: no checkpoint from phase 1; "
                        "skip finetune phase."
                    )

        def export_cnn() -> None:
            jdata = FioDic().load(input_cnn, {})
            selected_ckpt, completed_steps, weight_kind = _selected_checkpoint(
                out_cnn, jdata["training"]["save_ckpt"]
            )
            if selected_ckpt:
                _write_export_state(
                    out_cnn, selected_ckpt, completed_steps, weight_kind
                )
                try:
                    from deepmd.pt.entrypoints.main import freeze as pt_freeze

                    pt_freeze(model=selected_ckpt, output=frz_model_cnn)
                    log.info("APUMD: frozen model saved to %s", frz_model_cnn)
                except Exception as e:
                    if export == "pt" and not run_s2:
                        raise
                    log.warning("APUMD: failed to freeze model: %s", e)
                if _save_weight_from_ckpt(out_cnn, selected_ckpt, weight_cnn):
                    _update_config_from_weights(config_cnn, weight_cnn)
                    # A software-only QNN still needs the CNN lookup tables.
                    if export != "pt" or run_s2:
                        mapt(
                            apumd_config=config_cnn,
                            apumd_weight=weight_cnn,
                            apumd_map=map_cnn,
                        )
                    if export != "pt":
                        # B5/B8: the device package is produced on the main path so
                        # that a zero step QNN cannot be the only reason model.pb
                        # exists.
                        wrap(
                            apumd_config=config_cnn,
                            apumd_weight=weight_cnn,
                            apumd_map=map_cnn,
                            apumd_model=model_cnn,
                        )
                        _require_model_pb(model_cnn)
                        log.info("APUMD: device package written to %s", model_cnn)
                else:
                    log.warning(
                        "Cannot load PT checkpoint for weight export; skip "
                        "mapt/wrap in s1."
                    )
            elif export == "pt" and not run_s2:
                raise FileNotFoundError("Cannot locate CNN checkpoint for --export pt.")
            else:
                log.warning("Cannot locate PT checkpoint; skip freeze/mapt/wrap in s1.")

        if not run_s2 and rank == 0:
            export_cnn()

    if run_s2:
        # With --step all, --restart belongs to the CNN pass only.
        qnn_restart = restart if step == "s2" else None
        run_step0 = qnn_restart is None and qnn_policy["qnn_use_step0"]
        path_qnn = path_out
        config_qnn = os.path.join(path_out, "config_qnn.npy")
        input_qnn = os.path.join(path_out, "train_qnn.json")
        input_qnn_step0 = os.path.join(path_out, "train_qnn_step0.json")
        out_qnn_step0 = os.path.join(path_out, "out_qnn_step0.json")
        out_qnn = os.path.join(path_out, "out_qnn.json")

        def prepare_qnn() -> tuple[str | None, str]:
            # Keep the full CNN export inside the existing rank-zero broadcast.
            # A failed map or wrap must reach all workers before QNN training.
            if step == "all":
                export_cnn()
            qnn_map = map_cnn
            if step == "s2" and not os.path.isfile(map_cnn):
                if not os.path.isfile(weight_cnn):
                    raise FileNotFoundError(f"QNN initialization needs {weight_cnn}")
                mapt(
                    apumd_config=config_cnn,
                    apumd_weight=weight_cnn,
                    apumd_map=map_cnn,
                )
            _cnn_out_json = out_cnn  # apumd/out.json
            _input_for_qnn = _cnn_out_json if os.path.isfile(_cnn_out_json) else INPUT
            jdata = normalized_input(_input_for_qnn, path_cnn, config_cnn)
            if "training_data" not in jdata.get("training", {}):
                _orig = FioDic().load(INPUT, {})
                jdata["training"]["training_data"] = _orig.get("training", {}).get(
                    "training_data", {}
                )
            latest_cnn_ckpt = None
            if qnn_restart is None:
                latest_cnn_ckpt, _, _ = _selected_checkpoint(
                    out_cnn, jdata["training"]["save_ckpt"]
                )
                if latest_cnn_ckpt is None:
                    log.warning(
                        "Cannot find CNN checkpoint for the QNN compatibility check."
                    )
                else:
                    _check_init_model_compat(jdata["model"], latest_cnn_ckpt)
            jdata = normalized_input_qnn(
                jdata, path_qnn, config_cnn, weight_cnn, map_cnn, qnn_policy=qnn_policy
            )
            # ``apumd_export`` is the s1 bookkeeping record read from
            # ``out.json``; it is not part of the training schema and would
            # fail the strict validation of ``train_qnn.json``.
            jdata.pop("apumd_export", None)
            # Keep dmin TF-aligned: the QNN config inherits the CNN config, but
            # an older config.npy may still carry a stale value, so resolve it
            # again with the same TF priority before saving.
            _rcut_smth_qnn = float(apumd_cfg.dscp.get("rcut_smth", 0.5))
            _dmin_qnn, _dmin_src = _aligned_dmin(apumd_cfg.weight, _rcut_smth_qnn)
            _need_remap = False
            if _dmin_qnn is not None and apumd_cfg.dscp.get("dmin", 0) != _dmin_qnn:
                apumd_cfg.apply_min_nbor_dist(graph_value=_dmin_qnn)
                from deepmd.pt.apumd.utils.weight import get_normalize

                _davg, _dstd = get_normalize(apumd_cfg.weight)
                if _davg is not None and _dstd is not None:
                    apumd_cfg.get_s_range(_davg, _dstd)
                log.info(
                    "APUMD: QNN config aligned dmin=%.4f (%s) smin=%.4f smax=%.4f",
                    _dmin_qnn,
                    _dmin_src,
                    apumd_cfg.dscp.get("smin", -2),
                    apumd_cfg.dscp.get("smax", 14),
                )
                _need_remap = True
            apumd_cfg.save(config_qnn)
            # Re-generate map with corrected smin/smax when dmin changed.
            if _need_remap:
                qnn_map = os.path.join(path_out, "map_qnn.npy")
                mapt(
                    apumd_config=config_qnn,
                    apumd_weight=weight_cnn,
                    apumd_map=qnn_map,
                )
                log.info("APUMD: map_qnn.npy regenerated with corrected config")
            # mapt reinitializes the shared configuration. Keep the QNN
            # policy and publish the actual files used by the device packer.
            jdata["apumd"].update(config_file=config_qnn, map_file=qnn_map)
            if run_step0:
                jdata_step0 = _make_qnn_step0_input(
                    jdata,
                    path_qnn,
                    qnn_step0_lr=float(qnn_policy.get("qnn_step0_lr", 0.0)),
                )
                FioDic().save(input_qnn_step0, jdata_step0)
            FioDic().save(input_qnn, jdata)
            return latest_cnn_ckpt, qnn_map

        qnn_init, qnn_map = _prepare_qnn_on_primary(prepare_qnn)
        if is_distributed and rank != 0:
            _wait_for_file(input_qnn)
            if run_step0:
                _wait_for_file(input_qnn_step0)

        weight_qnn = os.path.join(path_out, "weight_qnn.npy")
        model_qnn = os.path.join(path_out, "model.pb")
        frz_model_qnn = os.path.join(path_out, "frozen_model_qnn.pth")
        if qnn_steps > 0:
            if run_step0:
                pt_train(
                    input_file=input_qnn_step0,
                    init_model=qnn_init,
                    restart=None,
                    finetune=None,
                    init_frz_model=None,
                    model_branch="",
                    skip_neighbor_stat=bool(
                        qnn_policy.get("qnn_skip_neighbor_stat", True)
                    ),
                    force_load=force_load,
                    output=out_qnn_step0,
                )
            pt_train(
                input_file=input_qnn,
                init_model=qnn_init,
                restart=qnn_restart,
                finetune=None,
                init_frz_model=None,
                model_branch="",
                skip_neighbor_stat=bool(qnn_policy.get("qnn_skip_neighbor_stat", True)),
                force_load=force_load,
                output=out_qnn,
            )
            if rank == 0:
                jdata = FioDic().load(input_qnn, {})
                selected_ckpt, completed_steps, weight_kind = _selected_checkpoint(
                    out_qnn, jdata["training"]["save_ckpt"]
                )
                if selected_ckpt:
                    _write_export_state(
                        out_qnn, selected_ckpt, completed_steps, weight_kind
                    )
                    try:
                        from deepmd.pt.entrypoints.main import freeze as pt_freeze

                        pt_freeze(model=selected_ckpt, output=frz_model_qnn)
                        log.warning(
                            "APUMD: %s is a dense TorchScript export of QNN-stage weights. "
                            "For quantized inference use the device package model.pb.",
                            frz_model_qnn,
                        )
                        FioDic().save(
                            f"{frz_model_qnn}.json",
                            {
                                "training_stage": "qnn",
                                "execution": "dense",
                                "quantized": False,
                                "checkpoint": os.path.basename(selected_ckpt),
                            },
                        )
                    except Exception as e:
                        if export == "pt":
                            raise
                        log.warning("APUMD: dense TorchScript export failed: %s", e)
                    if _save_weight_from_ckpt(out_qnn, selected_ckpt, weight_qnn):
                        if export == "pt":
                            log.info(
                                "APUMD: --export pt selects dense TorchScript only. The QNN device package requires --export all."
                            )
                        else:
                            # QNN weights overwrite the CNN device package path.
                            wrap(
                                apumd_config=config_qnn,
                                apumd_weight=weight_qnn,
                                apumd_map=qnn_map,
                                apumd_model=model_qnn,
                            )
                            _require_model_pb(model_qnn)
                            log.info(
                                "APUMD: QNN device package written to %s", model_qnn
                            )

                    else:
                        log.warning(
                            "Cannot load PT checkpoint; skip freeze/wrap in s2."
                        )
                else:
                    log.warning("Cannot locate PT checkpoint; skip freeze/wrap in s2.")
