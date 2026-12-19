# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import annotations

import glob
import json
import logging
import os
from typing import Optional

import numpy as np
import torch
from deepmd.pt.entrypoints.main import (
    train as pt_train,
)
from deepmd.pt.train import (
    training as pt_training,
)
from deepmd.pt.train.wrapper import (
    ModelWrapper,
)
from deepmd.pt.apumd.entrypoints.freeze import (
    save_weight_pt,
)
from deepmd.pt.apumd.entrypoints.mapt import (
    mapt,
)
from deepmd.pt.apumd.entrypoints.wrap import (
    wrap,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.fio import (
    FioDic,
)

log = logging.getLogger(__name__)


def _latest_ckpt_file(save_ckpt_prefix: str) -> Optional[str]:
    cands = sorted(glob.glob(save_ckpt_prefix + "-*.pt"))
    if not cands:
        cands = sorted(glob.glob(save_ckpt_prefix + "*.pt"))
    if not cands:
        return None
    return max(cands, key=os.path.getmtime)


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
    model = pt_training.get_model_for_wrapper(cfg["model"])
    wrapper = ModelWrapper(model)
    state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    wrapper.load_state_dict(state["model"] if "model" in state else state, strict=False)
    model_to_save = wrapper.model
    if isinstance(model_to_save, torch.nn.ModuleDict):
        model_to_save = model_to_save[next(iter(model_to_save.keys()))]
    save_weight_pt(model_to_save, weight_file)
    return True


def _update_config_from_weights(config_file: str, weight_file: str) -> None:
    """Compute smin/smax/dmin from CNN weights and update config.

    TF does this in descriptor.build() via check_switch_range(). PT needs
    to do it after CNN training completes, before building the mapping table.
    """
    from deepmd.pt.apumd.utils.weight import get_normalize

    apumd_cfg.init_from_jdata(
        {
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
    )

    davg, dstd = get_normalize(apumd_cfg.weight)
    if davg is not None and dstd is not None:
        # TF always uses rcut_smth as dmin because its weight.npy never
        # stores a meaningful min_nbor_dist (always 0).  The TF path is:
        #   check_switch_range -> if min_nbor_dist < 1e-6: dmin = rcut_smth
        # To stay aligned we simply use rcut_smth unconditionally.
        rcut_smth = float(apumd_cfg.dscp.get("rcut_smth", 0.5))
        apumd_cfg.dscp["dmin"] = rcut_smth
        log.info(
            "APUMD: using rcut_smth=%.4f as dmin (TF-aligned)",
            rcut_smth,
        )
        # Compute smin/smax from davg/dstd
        apumd_cfg.get_s_range(davg, dstd)
        apumd_cfg.save(config_file)
        log.info(
            "APUMD: updated config smin=%.4f smax=%.4f dmin=%.4f",
            apumd_cfg.dscp.get("smin", -2),
            apumd_cfg.dscp.get("smax", 14),
            apumd_cfg.dscp.get("dmin", 0),
        )


def _check_init_model_compat(model_cfg: dict, ckpt_file: str) -> None:
    """Validate init_model checkpoint compatibility with current model structure.

    Raises RuntimeError when missing/unexpected keys are detected to avoid silent
    partial restore in CNN->QNN handoff.
    """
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


def normalized_input(input_file: str, path_cnn: str, config_cnn: str) -> dict:
    jdata = FioDic().load(input_file, {})
    apumd = jdata.get("apumd", {}).copy()
    apumd["enable"] = True
    apumd["config_file"] = config_cnn
    apumd_cfg.init_from_jdata(apumd)
    apumd_cfg.init_from_deepmd_input(jdata.get("model", {}))
    apumd_cfg.init_train_mode("cnn")
    model_cfg = None
    if hasattr(apumd_cfg, "get_model_jdata"):
        try:
            model_cfg = apumd_cfg.get_model_jdata()
        except Exception:
            model_cfg = None
    if model_cfg is not None:
        # Merge PT-specific keys from jdata (e.g. descriptor.type, tebd_input_mode)
        # that TF get_model_jdata does not produce
        _user_dscp = jdata.get("model", {}).get("descriptor", {})
        _model_dscp = model_cfg.get("descriptor", {})
        _model_dscp.update(_user_dscp)
        model_cfg["descriptor"] = _model_dscp
        # Keep fitting_net architecture/hparams from user input when provided.
        _user_fitn = jdata.get("model", {}).get("fitting_net", {})
        _model_fitn = model_cfg.get("fitting_net", {})
        _model_fitn.update(_user_fitn)
        model_cfg["fitting_net"] = _model_fitn
        # Always use type_map from user jdata (get_model_jdata may return empty list)
        _user_type_map = jdata.get("model", {}).get("type_map") or jdata.get(
            "apumd", {}
        ).get("type_map")
        if _user_type_map:
            model_cfg["type_map"] = _user_type_map
        # Preserve PT-only top-level model keys (e.g. data_stat_nbatch)
        for _k in ("data_stat_nbatch", "data_stat_protect_ratio"):
            if _k in jdata.get("model", {}):
                model_cfg[_k] = jdata["model"][_k]
        dscp = model_cfg.get("descriptor", {})
    if model_cfg is None:
        model_cfg = jdata.get("model", {})
        dscp_cfg = model_cfg.get("descriptor", {})
        key_alias = {
            "rcut": ["rcut"],
            "rcut_smth": ["rcut_smth"],
            "sel": ["sel", "SEL"],
            "neuron": ["neuron"],
            "axis_neuron": ["axis_neuron", "M2"],
            "type_one_side": ["type_one_side"],
        }
        for out_k, srcs in key_alias.items():
            for sk in srcs:
                if sk in apumd_cfg.dscp:
                    dscp_cfg[out_k] = apumd_cfg.dscp[sk]
                    break
        # Keep TF behavior: prefer APUMD-side type_one_side if explicitly provided.
        if "type_one_side" in apumd:
            dscp_cfg["type_one_side"] = bool(apumd["type_one_side"])
        model_cfg["descriptor"] = dscp_cfg
    # Ensure user-specified descriptor keys take priority over get_model_jdata defaults.
    _user_dscp_all = jdata.get("model", {}).get("descriptor", {})
    if _user_dscp_all:
        dscp_cfg = model_cfg.get("descriptor", {})
        for _k in (
            "type_one_side",
            "attn",
            "attn_layer",
            "attn_dotr",
            "attn_mask",
            "tebd_input_mode",
            "smooth_type_embdding",
            "precision",
            "type",
        ):
            if _k in _user_dscp_all:
                dscp_cfg[_k] = _user_dscp_all[_k]
        model_cfg["descriptor"] = dscp_cfg
    jdata["model"] = model_cfg
    jdata["apumd"] = apumd_cfg.get_apumd_jdata()
    train_cfg = jdata.get("training", {})
    train_cfg["disp_file"] = os.path.join(
        path_cnn, os.path.basename(train_cfg.get("disp_file", "lcurve.out"))
    )
    train_cfg["save_ckpt"] = os.path.join(
        path_cnn, os.path.basename(train_cfg.get("save_ckpt", "model.ckpt"))
    )
    # PT uses numb_steps; rename stop_batch alias for strict argcheck compatibility
    if "stop_batch" in train_cfg and "numb_steps" not in train_cfg:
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
    a partially-written file to worker nodes."""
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
    expected_value,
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
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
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
    import re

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
    training phases.  ``pt_train`` will skip re-init if already active."""
    import gc

    from torch.distributed import (
        destroy_process_group,
        init_process_group,
        is_available,
        is_initialized,
    )

    if is_available() and is_initialized():
        destroy_process_group()
    gc.collect()
    torch.cuda.empty_cache()
    if os.environ.get("LOCAL_RANK") is not None:
        init_process_group(backend="cuda:nccl,cpu:gloo")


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
    enable_compile: bool = False,
    use_make_fx: bool = False,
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
            os.path.dirname(train_cfg.get("disp_file", "apumd_out/lcurve.out")),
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
        output=out_cnn,
        enable_compile=enable_compile,
        use_make_fx=use_make_fx,
    )


def _sanitize_apumd_params(user_input: dict) -> dict:
    """Enforce hardware-compatible APUMD parameter constraints.

    Allowed values: max_nnei=256, net_size=128, sel in [128..256].
    Out-of-range values are silently clamped to defaults.
    """
    apumd = user_input.get("apumd", {})
    changed = []

    if int(apumd.get("max_nnei", 256)) != 256:
        changed.append(f"max_nnei: {apumd['max_nnei']} -> 256")
        apumd["max_nnei"] = 256

    if int(apumd.get("net_size", 128)) != 128:
        changed.append(f"net_size: {apumd['net_size']} -> 128")
        apumd["net_size"] = 128

    sel = int(apumd.get("sel", 256))
    if sel < 128 or sel > 256:
        clamped = max(128, min(256, sel))
        changed.append(f"sel: {sel} -> {clamped}")
        apumd["sel"] = clamped

    # Also fix descriptor sel to match apumd sel
    model_sel = user_input.get("model", {}).get("descriptor", {}).get("sel")
    apumd_sel = int(apumd.get("sel", 256))
    if model_sel is not None:
        m_sel = (
            int(model_sel)
            if isinstance(model_sel, (int, float))
            else int(sum(model_sel))
        )
        if m_sel != apumd_sel:
            changed.append(f"model.descriptor.sel: {model_sel} -> {apumd_sel}")
            user_input.setdefault("model", {}).setdefault("descriptor", {})["sel"] = (
                apumd_sel
            )

    user_input["apumd"] = apumd
    if changed:
        log.warning(
            "APUMD parameter auto-corrected for hardware compatibility: %s",
            "; ".join(changed),
        )
    return user_input


def train_apumd(
    *,
    INPUT: str,
    init_model: Optional[str],
    restart: Optional[str],
    skip_neighbor_stat: bool = False,
    **kwargs,
) -> None:
    rank = int(os.environ.get("RANK", 0))
    is_distributed = os.environ.get("LOCAL_RANK") is not None
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    user_input = FioDic().load(INPUT, {})
    user_input = _sanitize_apumd_params(user_input)
    mn_cfg = _resolve_multi_node_cfg(user_input, world_size)
    qnn_policy = _resolve_qnn_policy(user_input)
    enable_compile = bool(user_input.get("apumd", {}).get("enable_compile", False))
    use_make_fx = bool(user_input.get("apumd", {}).get("use_make_fx", False))
    path_out = "apumd_out"
    path_cnn = path_out
    os.makedirs(path_out, exist_ok=True)
    config_cnn = os.path.join(path_out, "config.npy")
    input_cnn = os.path.join(path_out, "train.json")
    weight_cnn = os.path.join(path_out, "weight.npy")
    map_cnn = os.path.join(path_out, "map.npy")
    out_cnn = os.path.join(path_out, "out.json")
    step = "all"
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
                        enable_compile=enable_compile,
                        use_make_fx=use_make_fx,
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
                        output=out_cnn,
                        enable_compile=enable_compile,
                        use_make_fx=use_make_fx,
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
                            enable_compile=enable_compile,
                            use_make_fx=use_make_fx,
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
                    output=out_cnn,
                    enable_compile=enable_compile,
                    use_make_fx=use_make_fx,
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
                init_model=init_model,
                restart=restart,
                finetune=None,
                init_frz_model=None,
                model_branch="",
                skip_neighbor_stat=False,
                output=out_cnn,
                enable_compile=enable_compile,
                use_make_fx=use_make_fx,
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
                        enable_compile=enable_compile,
                        use_make_fx=use_make_fx,
                    )
                else:
                    log.warning(
                        "Multi-node training: no checkpoint from phase 1; "
                        "skip finetune phase."
                    )
        if rank == 0:
            jdata = FioDic().load(input_cnn, {})
            latest_ckpt = _latest_ckpt_file(jdata["training"]["save_ckpt"])
            if latest_ckpt:
                try:
                    from deepmd.pt.entrypoints.main import freeze as pt_freeze

                    pt_freeze(model=latest_ckpt, output=frz_model_cnn)
                    log.info("APUMD: frozen model saved to %s", frz_model_cnn)
                except Exception as e:
                    log.warning("APUMD: failed to freeze model: %s", e)
                if _save_weight_from_ckpt(out_cnn, latest_ckpt, weight_cnn):
                    _update_config_from_weights(config_cnn, weight_cnn)
                    mapt(
                        apumd_config=config_cnn,
                        apumd_weight=weight_cnn,
                        apumd_map=map_cnn,
                    )
                else:
                    log.warning(
                        "Cannot load PT checkpoint for weight export; skip mapt in s1."
                    )
            else:
                log.warning("Cannot locate PT checkpoint; skip freeze/mapt in s1.")
    if step in ("s2", "all"):
        path_qnn = path_out
        config_qnn = os.path.join(path_out, "config_qnn.npy")
        input_qnn = os.path.join(path_out, "train_qnn.json")
        input_qnn_step0 = os.path.join(path_out, "train_qnn_step0.json")
        out_qnn_step0 = os.path.join(path_out, "out_qnn_step0.json")
        out_qnn = os.path.join(path_out, "out_qnn.json")

        if rank == 0:
            _cnn_out_json = out_cnn  # apumd_out/out.json
            _input_for_qnn = _cnn_out_json if os.path.isfile(_cnn_out_json) else INPUT
            jdata = normalized_input(_input_for_qnn, path_cnn, config_cnn)
            if "training_data" not in jdata.get("training", {}):
                _orig = FioDic().load(INPUT, {})
                jdata["training"]["training_data"] = _orig.get("training", {}).get(
                    "training_data", {}
                )
            cnn_ckpt_prefix = jdata["training"]["save_ckpt"]
            latest_cnn_ckpt = _latest_ckpt_file(cnn_ckpt_prefix)
            if latest_cnn_ckpt is None:
                log.warning(
                    "Cannot find CNN checkpoint for QNN init_model; fallback to random init."
                )
            else:
                _check_init_model_compat(jdata["model"], latest_cnn_ckpt)
            jdata = normalized_input_qnn(
                jdata, path_qnn, config_cnn, weight_cnn, map_cnn, qnn_policy=qnn_policy
            )
            FioDic().save(input_qnn, jdata)
            if qnn_policy.get("qnn_use_step0", True):
                jdata_step0 = _make_qnn_step0_input(
                    jdata,
                    path_qnn,
                    qnn_step0_lr=float(qnn_policy.get("qnn_step0_lr", 0.0)),
                )
                FioDic().save(input_qnn_step0, jdata_step0)
            # Ensure dmin = rcut_smth in QNN config (TF-aligned).
            # The CNN config may have been written with actual min_nbor_dist
            # from a prior code version; override it here before saving.
            _rcut_smth_qnn = float(apumd_cfg.dscp.get("rcut_smth", 0.5))
            _need_remap = False
            if apumd_cfg.dscp.get("dmin", 0) != _rcut_smth_qnn:
                apumd_cfg.dscp["dmin"] = _rcut_smth_qnn
                from deepmd.pt.apumd.utils.weight import get_normalize

                _davg, _dstd = get_normalize(apumd_cfg.weight)
                if _davg is not None and _dstd is not None:
                    apumd_cfg.get_s_range(_davg, _dstd)
                log.info(
                    "APUMD: QNN config overridden dmin=%.4f smin=%.4f smax=%.4f",
                    apumd_cfg.dscp.get("dmin", 0),
                    apumd_cfg.dscp.get("smin", -2),
                    apumd_cfg.dscp.get("smax", 14),
                )
                _need_remap = True
            apumd_cfg.save(config_qnn)
            # Re-generate map with corrected smin/smax when dmin changed.
            if _need_remap:
                map_qnn = os.path.join(path_out, "map_qnn.npy")
                mapt(
                    apumd_config=config_qnn,
                    apumd_weight=weight_cnn,
                    apumd_map=map_qnn,
                )
                map_cnn = map_qnn  # use corrected map for wrap
                log.info("APUMD: map_qnn.npy regenerated with corrected config")
            qnn_numb_steps = jdata["training"].get("numb_steps", 0)
        else:
            qnn_numb_steps = 0

        if is_distributed and rank != 0:
            _wait_for_file(input_qnn)

        if rank == 0:
            pass  # qnn_numb_steps already set above
        else:
            _qnn_jdata = FioDic().load(input_qnn, {})
            qnn_numb_steps = _qnn_jdata.get("training", {}).get("numb_steps", 0)

        weight_qnn = os.path.join(path_out, "weight_qnn.npy")
        model_qnn = os.path.join(path_out, "model.pb")
        frz_model_qnn = os.path.join(path_out, "frozen_model_qnn.pth")
        if qnn_numb_steps > 0:
            if qnn_policy.get("qnn_use_step0", True):
                pt_train(
                    input_file=input_qnn_step0,
                    init_model=None,
                    restart=None,
                    finetune=None,
                    init_frz_model=None,
                    model_branch="",
                    skip_neighbor_stat=bool(
                        qnn_policy.get("qnn_skip_neighbor_stat", True)
                    ),
                    output=out_qnn_step0,
                )
            pt_train(
                input_file=input_qnn,
                init_model=None,
                restart=None,
                finetune=None,
                init_frz_model=None,
                model_branch="",
                skip_neighbor_stat=bool(qnn_policy.get("qnn_skip_neighbor_stat", True)),
                output=out_qnn,
            )
            if rank == 0:
                jdata = FioDic().load(input_qnn, {})
                latest_ckpt = _latest_ckpt_file(jdata["training"]["save_ckpt"])
                if latest_ckpt:
                    try:
                        from deepmd.pt.entrypoints.main import freeze as pt_freeze

                        pt_freeze(model=latest_ckpt, output=frz_model_qnn)
                        log.info("APUMD: QNN frozen model saved to %s", frz_model_qnn)
                    except Exception as e:
                        log.warning("APUMD: failed to freeze QNN model: %s", e)
                    if _save_weight_from_ckpt(out_qnn, latest_ckpt, weight_qnn):
                        wrap(
                            apumd_config=config_qnn,
                            apumd_weight=weight_qnn,
                            apumd_map=map_cnn,
                            apumd_model=model_qnn,
                        )
                    else:
                        log.warning(
                            "Cannot load PT checkpoint for weight export; skip wrap in s2."
                        )
                else:
                    log.warning("Cannot locate PT checkpoint; skip freeze/wrap in s2.")
        else:
            if rank == 0:
                log.info(
                    "APUMD: QNN numb_steps=0, skip training. Direct freeze + wrap from CNN weights."
                )
                jdata = FioDic().load(input_cnn, {})
                cnn_ckpt_prefix = jdata["training"]["save_ckpt"]
                latest_cnn_ckpt2 = _latest_ckpt_file(cnn_ckpt_prefix)
                if latest_cnn_ckpt2:
                    try:
                        from deepmd.pt.entrypoints.main import freeze as pt_freeze

                        pt_freeze(model=latest_cnn_ckpt2, output=frz_model_qnn)
                        log.info("APUMD: QNN frozen model saved to %s", frz_model_qnn)
                    except Exception as e:
                        log.warning("APUMD: failed to freeze QNN model: %s", e)
                    _cfg_json = out_cnn if os.path.isfile(out_cnn) else input_qnn
                    if _save_weight_from_ckpt(_cfg_json, latest_cnn_ckpt2, weight_qnn):
                        wrap(
                            apumd_config=config_qnn,
                            apumd_weight=weight_qnn,
                            apumd_map=map_cnn,
                            apumd_model=model_qnn,
                        )
                    else:
                        log.warning(
                            "Cannot load CNN checkpoint for QNN wrap; skip wrap in s2."
                        )
                else:
                    log.warning(
                        "Cannot locate CNN checkpoint for QNN 0-step; skip freeze/wrap."
                    )
