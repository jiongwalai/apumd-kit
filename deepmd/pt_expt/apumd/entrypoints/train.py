# SPDX-License-Identifier: LGPL-3.0-or-later
"""``dp --pt-expt train-apumd`` — APUMD training on the pt_expt backend.

Pipeline (mirrors the PT backend, same artifact names):

- s1: CNN training pass.  The derived model is a pt_expt ``se_atten`` (dpa1)
  descriptor with ``attn_layer=0`` plus an ``ener`` fitting net with the
  APUMD ``tanh4`` activation; the CNN recovered-switch replacement is
  installed on the descriptor's ``env_mat`` (see
  :mod:`deepmd.pt_expt.apumd.descriptor`).
- export: weight.npy (APUMD-standard key namespace), config.npy, map.npy via
  the backend-agnostic ``mapt``, and the device package ``model.pb`` via
  ``wrap`` (NBIT-encoded — with ``apumd.mod: qnn`` this one-step package IS
  the QNN device package, TensorFlow parity).
- s2 (optional, ``apumd.qnn_numb_steps > 0`` and ``mod != "qnn"``): QNN
  quantize fine-tuning with the fixed-table quantized descriptor
  (``quantize_descriptor=True``), initialized from the s1 checkpoint through
  the pt_expt trainer's native ``init_model`` path (the fitting input
  dimension is identical between the two passes by construction:
  ``M1 * axis_neuron == M1 * M2``).
"""

from __future__ import annotations

import copy
import glob
import logging
import os
import re
from typing import (
    Any,
)

import torch

from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.fio import (
    FioDic,
)

log = logging.getLogger(__name__)

_PATH_OUT = "apumd"


def _latest_ckpt(save_ckpt_prefix: str) -> str | None:
    """Return the latest pt_expt checkpoint under ``save_ckpt_prefix``.

    pt_expt checkpoint store names are ``<prefix>-<step>.pt`` (plus optional
    EMA copies); the highest step wins.
    """
    cands = []
    for path in glob.glob(f"{save_ckpt_prefix}*.pt"):
        m = re.search(r"-(\d+)\.pt$", path)
        if m is not None and "ema" not in os.path.basename(path).lower():
            cands.append((int(m.group(1)), path))
    if cands:
        return max(cands)[1]
    # The trainer also publishes a ``<save_ckpt>.pt`` symlink to the final
    # checkpoint; accept it when no step-suffixed candidate is visible (e.g.
    # the periodic store lives in a different save_dir).
    final_link = f"{save_ckpt_prefix}.pt"
    if os.path.isfile(final_link):
        return final_link
    return None


def _run_pt_expt_training(
    *,
    input_file: str,
    output: str,
    init_model: str | None,
    restart: str | None,
    finetune: str | None,
    skip_neighbor_stat: bool,
) -> None:
    """Run one pt_expt training pass with APUMD hooks installed."""
    from deepmd.dpmodel.train.entrypoint import (
        TrainEntrypointOptions,
    )
    from deepmd.pt_expt.apumd.model import (
        install_apumd_hooks,
    )
    from deepmd.pt_expt.entrypoints.main import (
        PTExptTrainEntrypoint,
        get_trainer,
    )

    class _Entrypoint(PTExptTrainEntrypoint):
        def run_training(self, config, options, neighbor_stat) -> None:  # noqa: ANN001
            trainer = get_trainer(
                config,
                options.init_model,
                options.restart,
                finetune_model=options.finetune,
                finetune_links=self.finetune_links,
                shared_links=self.shared_links,
            )
            model = trainer.model
            models = model.values() if hasattr(model, "values") else [model]
            for sub in models:
                install_apumd_hooks(sub)
            trainer.run()

    entrypoint = _Entrypoint()
    entrypoint.run(
        TrainEntrypointOptions(
            input_file=input_file,
            output=output,
            init_model=init_model,
            restart=restart,
            finetune=finetune,
            model_branch="",
            use_pretrain_script=False,
            skip_neighbor_stat=skip_neighbor_stat,
        )
    )


def _normalized_input(
    user_input: dict,
    input_file: str,
    *,
    qnn: bool,
    qnn_numb_steps: int,
) -> dict:
    """Build the normalized training config for one pass."""
    from deepmd.pt_expt.apumd.model import (
        derive_apumd_model,
    )

    model_cfg, _apumd_block, _rcut, _rcut_smth, _type_map, _max_nnei = (
        derive_apumd_model(user_input, input_file)
    )
    if qnn:
        apumd_cfg.init_train_mode("qnn")
    train_cfg = dict(user_input.get("training") or {})
    # Keep every APUMD artifact (checkpoints, lcurve, config) inside the
    # apumd/ output dir, same discipline as the PT backend's path_cnn.
    train_cfg["save_dir"] = _PATH_OUT
    train_cfg["disp_file"] = os.path.join(
        _PATH_OUT, os.path.basename(train_cfg.get("disp_file", "lcurve.out"))
    )
    ckpt_stem = os.path.basename(train_cfg.get("save_ckpt", "model.ckpt"))
    if qnn:
        # The QNN pass gets its own checkpoint prefix so the two stores never
        # mix (the s1 export must keep selecting the s1 checkpoint).
        stem, ext = os.path.splitext(ckpt_stem)
        ckpt_stem = f"{stem}_qnn{ext or '.ckpt'}"
    train_cfg["save_ckpt"] = os.path.join(_PATH_OUT, ckpt_stem)
    if "stop_batch" in train_cfg:
        train_cfg["numb_steps"] = train_cfg.pop("stop_batch")
    if qnn:
        train_cfg["numb_steps"] = int(qnn_numb_steps)
    opt_cfg = copy.deepcopy(user_input.get("optimizer") or {})
    jdata: dict[str, Any] = {
        "model": model_cfg,
        "training": train_cfg,
        # carried through verbatim; the APUMD entrypoint only constrains the
        # model, the loss/optimizer/learning-rate blocks stay user-authored
        "loss": copy.deepcopy(user_input.get("loss") or {"type": "ener"}),
        "learning_rate": copy.deepcopy(
            user_input.get("learning_rate") or {"type": "exp", "start_lr": 1e-3}
        ),
        "optimizer": opt_cfg if opt_cfg.get("type") else {"type": "Adam"},
    }
    # The apumd block is validated by argcheck (``apumd_args``) and records
    # the runtime mode for any consumer that re-reads the input file.
    apumd_jdata = apumd_cfg.get_apumd_jdata()
    apumd_jdata["quantize_descriptor"] = bool(qnn)
    apumd_jdata["quantize_fitting_net"] = bool(qnn)
    jdata["apumd"] = apumd_jdata
    return jdata


def _export_weight(
    model_cfg: dict,
    ckpt_file: str,
    weight_file: str,
    out_json: str | None,
) -> bool:
    """Build a fresh model, load the checkpoint, and export the weight dict."""
    from deepmd.pt_expt.apumd.freeze import (
        save_weight_pt_expt,
    )
    from deepmd.pt_expt.apumd.model import (
        build_model,
    )

    state = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    state = state["model"] if "model" in state else state
    # The pt_expt trainer wraps every model in a multi-task branch namespace
    # (``model.<branch>.<key>``); the export model is the plain DP model.
    if any(k.startswith("model.") for k in state):
        state = {re.sub(r"^model\.[^.]+\.", "", k): v for k, v in state.items()}
    # ZBL composite: the device pack carries the DP sub-model only; rewrite
    # the composite keys to the standard layout (same rule as the PT backend).
    is_zbl = any("atomic_model.models.0." in k for k in state)
    cfg = copy.deepcopy(model_cfg)
    if is_zbl:
        state = {
            k.replace("atomic_model.models.0.", "atomic_model."): v
            for k, v in state.items()
            if "atomic_model.models.0." in k or k in ("_extra_state", "_min_nbor_dist")
        }
        for zkey in ("use_srtab", "smin_alpha", "sw_rmin", "sw_rmax"):
            cfg.pop(zkey, None)
    model = build_model(cfg)
    missing_unexpected = model.load_state_dict(state, strict=False)
    log.info(
        "APUMD(pt_expt): checkpoint load for export: %d missing, %d unexpected",
        len(missing_unexpected.missing_keys),
        len(missing_unexpected.unexpected_keys),
    )
    save_weight_pt_expt(model, weight_file)
    return True


def train_apumd(
    *,
    INPUT: str,
    step: str = "all",
    init_model: str | None = None,
    restart: str | None = None,
    finetune: str | None = None,
    skip_neighbor_stat: bool = False,
    export: str | None = None,
    **kwargs: Any,
) -> None:
    """Train an APUMD model on the pt_expt backend and export the device pack."""
    from deepmd.pt.apumd.entrypoints.mapt import (
        mapt,
    )
    from deepmd.pt.apumd.entrypoints.train import (
        _resolve_mod,
        _resolve_qnn_policy,
    )
    from deepmd.pt.apumd.entrypoints.wrap import (
        wrap,
    )

    if step not in ("all", "s1", "s2"):
        raise ValueError(f"Unknown --step {step!r}; expected one of all/s1/s2.")
    del kwargs

    user_input = FioDic().load(INPUT, {})
    qnn_policy = _resolve_qnn_policy(user_input)
    mod = _resolve_mod(user_input.get("apumd", {}) or {})
    if mod == "qnn" and step == "s2":
        raise ValueError(
            "apumd.mod='qnn' is a one-step mode; --step s2 has nothing to resume."
        )
    qnn_steps = int(qnn_policy.get("qnn_numb_steps", 0) or 0)
    if mod == "qnn" and qnn_steps > 0:
        log.warning(
            "APUMD: apumd.mod='qnn' runs one-step; ignoring qnn_numb_steps=%d.",
            qnn_steps,
        )

    os.makedirs(_PATH_OUT, exist_ok=True)
    config_cnn = os.path.join(_PATH_OUT, "config.npy")
    input_cnn = os.path.join(_PATH_OUT, "train.json")
    weight_cnn = os.path.join(_PATH_OUT, "weight.npy")
    map_cnn = os.path.join(_PATH_OUT, "map.npy")
    model_pb = os.path.join(_PATH_OUT, "model.pb")
    out_cnn = os.path.join(_PATH_OUT, "out.json")

    run_s2 = step in ("s2", "all") and qnn_steps > 0 and mod != "qnn"

    if step in ("s1", "all"):
        # --- s1: CNN pass -------------------------------------------------
        jdata = _normalized_input(user_input, INPUT, qnn=False, qnn_numb_steps=0)
        FioDic().save(input_cnn, jdata)
        apumd_cfg.save(config_cnn)
        _run_pt_expt_training(
            input_file=input_cnn,
            output=out_cnn,
            init_model=init_model,
            restart=restart,
            finetune=finetune,
            skip_neighbor_stat=skip_neighbor_stat,
        )
        ckpt_prefix = jdata["training"]["save_ckpt"]
        latest = _latest_ckpt(ckpt_prefix)
        if latest is None:
            log.warning(
                "APUMD(pt_expt): no checkpoint found under %s; skip export.",
                ckpt_prefix,
            )
            return
        log.info("APUMD(pt_expt): selected checkpoint %s", latest)
        _export_weight(jdata["model"], latest, weight_cnn, out_cnn)
        mapt(apumd_config=config_cnn, apumd_weight=weight_cnn, apumd_map=map_cnn)
        wrap(
            apumd_config=config_cnn,
            apumd_weight=weight_cnn,
            apumd_map=map_cnn,
            apumd_model=model_pb,
        )
        log.info(
            "APUMD(pt_expt): %s device package written to %s",
            "QNN (one-step, TF parity)" if mod == "qnn" else "CNN",
            model_pb,
        )
    if not run_s2:
        log.info("APUMD(pt_expt): training completed.")
        return

    # --- s2: QNN quantize fine-tuning ------------------------------------
    config_qnn = os.path.join(_PATH_OUT, "config_qnn.npy")
    input_qnn = os.path.join(_PATH_OUT, "train_qnn.json")
    weight_qnn = os.path.join(_PATH_OUT, "weight_qnn.npy")
    out_qnn = os.path.join(_PATH_OUT, "out_qnn.json")

    # The QNN tables come from the s1 map/weight artifacts.
    jdata_qnn = _normalized_input(
        user_input if not os.path.isfile(out_cnn) else FioDic().load(out_cnn, {}),
        INPUT,
        qnn=True,
        qnn_numb_steps=qnn_steps,
    )
    FioDic().save(input_qnn, jdata_qnn)
    apumd_cfg.save(config_qnn)
    ckpt_prefix_cnn = os.path.join(
        _PATH_OUT,
        os.path.basename(
            (user_input.get("training") or {}).get("save_ckpt", "model.ckpt")
        ),
    )
    latest_cnn = _latest_ckpt(ckpt_prefix_cnn)
    if latest_cnn is None:
        log.warning(
            "APUMD(pt_expt): no s1 checkpoint for QNN init; fallback to random init."
        )
    _run_pt_expt_training(
        input_file=input_qnn,
        output=out_qnn,
        init_model=latest_cnn,
        restart=None,
        finetune=None,
        skip_neighbor_stat=bool(qnn_policy.get("qnn_skip_neighbor_stat", True)),
    )
    latest_qnn = _latest_ckpt(jdata_qnn["training"]["save_ckpt"])
    if latest_qnn is None:
        log.warning("APUMD(pt_expt): no QNN checkpoint; skip QNN export.")
        return
    _export_weight(jdata_qnn["model"], latest_qnn, weight_qnn, out_qnn)
    wrap(
        apumd_config=config_qnn,
        apumd_weight=weight_qnn,
        apumd_map=map_cnn,
        apumd_model=model_pb,
    )
    log.info("APUMD(pt_expt): QNN device package written to %s", model_pb)
    log.info("APUMD(pt_expt): training completed.")
