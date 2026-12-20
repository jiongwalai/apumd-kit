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
- s2 (optional, ``apumd.qnn_numb_steps > 0`` and ``mod != "qnn"``): initialize
  the trainer from the s1 checkpoint and fine-tune the quantized fitting
  network against the fixed descriptor tables produced by s1.
"""

from __future__ import annotations

import copy
import glob
import logging
import os
import re
from contextlib import (
    contextmanager,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import torch.distributed as dist

from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.fio import (
    FioDic,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

log = logging.getLogger(__name__)

_PATH_OUT = "apumd"


@contextmanager
def _training_session(input_file: str, config: dict) -> Iterator[None]:
    """Keep the trainer's process group alive across all stages and exports."""
    from deepmd.dpmodel.train.entrypoint import (
        TrainEntrypointOptions,
    )
    from deepmd.pt_expt.entrypoints.main import (
        PTExptTrainEntrypoint,
    )
    from deepmd.pt_expt.utils.env import (
        DEVICE,
    )

    if os.environ.get("LOCAL_RANK") is not None:
        if not dist.is_available():
            raise RuntimeError("Distributed PT-Expt APUMD requires torch.distributed.")
        # The regular PT-Expt launcher requests both NCCL and Gloo. A CPU
        # build may only have Gloo. Keep any caller-owned group intact.
        if DEVICE.type == "cpu" and not dist.is_initialized():
            if not dist.is_gloo_available():
                raise RuntimeError("Distributed CPU PT-Expt APUMD requires Gloo.")
            dist.init_process_group(backend="gloo")
            try:
                yield
            finally:
                dist.destroy_process_group()
            return
    owner = PTExptTrainEntrypoint()
    options = TrainEntrypointOptions(input_file=input_file)
    owner.setup_run(options, config)
    try:
        yield
    finally:
        owner.teardown_run(options, config)


def _on_primary(action: Callable[..., Any], *args: Any) -> Any:
    """Publish rank zero's result or error before workers use its files."""
    if not (dist.is_available() and dist.is_initialized()):
        return action(*args)
    message: list[Any] = [None, None]
    if dist.get_rank() == 0:
        try:
            message[0] = action(*args)
        except Exception as exc:
            message[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(message, src=0)
    if message[1] is not None:
        raise RuntimeError(f"APUMD(pt_expt) rank zero failed: {message[1]}")
    return message[0]


def _latest_ckpt(save_ckpt_prefix: str) -> str | None:
    """Return the latest pt_expt checkpoint under ``save_ckpt_prefix``.

    pt_expt checkpoint store names are ``<prefix>-<step>.pt`` (plus optional
    EMA copies); the highest step wins.
    """
    cands = []
    for path in glob.glob(f"{glob.escape(save_ckpt_prefix)}-*.pt"):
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


def _require_ckpt(prefix: str) -> str:
    checkpoint = _latest_ckpt(prefix)
    if checkpoint is None:
        raise FileNotFoundError(
            f"APUMD(pt_expt): no checkpoint under {prefix}, cannot export."
        )
    return checkpoint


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
        def dump_config(self, config: dict[str, Any], output: str) -> None:
            _on_primary(super().dump_config, config, output)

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
            if isinstance(neighbor_stat, dict):
                for key, distance in neighbor_stat.items():
                    model[key].min_nbor_dist = distance
            elif neighbor_stat is not None:
                model.min_nbor_dist = neighbor_stat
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
    qnn_policy: dict | None = None,
) -> dict:
    """Build the normalized training config for one pass."""
    from deepmd.pt_expt.apumd.model import (
        derive_apumd_model,
    )

    model_cfg, _apumd_block, _rcut, _rcut_smth, _type_map, _max_nnei = (
        derive_apumd_model(user_input, input_file)
    )
    train_cfg = dict(user_input.get("training") or {})
    # Keep every APUMD artifact (checkpoints, lcurve, config) inside the
    # apumd/ output dir, same discipline as the PT backend's path_cnn.
    train_cfg["save_dir"] = _PATH_OUT
    train_cfg["disp_file"] = os.path.join(
        _PATH_OUT, os.path.basename(train_cfg.get("disp_file", "lcurve.out"))
    )
    ckpt_stem = os.path.basename(train_cfg.get("save_ckpt", "model.ckpt"))
    train_cfg["save_ckpt"] = os.path.join(_PATH_OUT, ckpt_stem)
    if "stop_batch" in train_cfg:
        train_cfg["numb_steps"] = train_cfg.pop("stop_batch")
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
    if "validating" in user_input:
        jdata["validating"] = copy.deepcopy(user_input["validating"])
    # The apumd block is validated by argcheck (``apumd_args``) and records
    # the runtime mode for any consumer that re-reads the input file.
    jdata["apumd"] = copy.deepcopy(apumd_cfg.get_apumd_jdata())
    if qnn:
        from deepmd.pt.apumd.entrypoints.train import (
            normalized_input_qnn,
        )

        # DDP must know the descriptor is frozen when it constructs its
        # reducer, before the per-instance QNN hooks can be installed.
        model_cfg["descriptor"]["trainable"] = False
        # The s1 input was normalized before export, so its map and weight
        # paths can still be "none". Reload the actual artifacts just as PT does.
        jdata = normalized_input_qnn(
            jdata,
            _PATH_OUT,
            os.path.join(_PATH_OUT, "config.npy"),
            os.path.join(_PATH_OUT, "weight.npy"),
            os.path.join(_PATH_OUT, "map.npy"),
            qnn_policy={**(qnn_policy or {}), "qnn_numb_steps": qnn_numb_steps},
        )
        if not apumd_cfg.map or not apumd_cfg.weight:
            raise ValueError(
                "APUMD(pt_expt): s2 requires nonempty apumd/map.npy and "
                "apumd/weight.npy from s1."
            )
    return jdata


def _export_weight(
    model_cfg: dict,
    ckpt_file: str,
    weight_file: str,
    out_json: str | None,
) -> bool:
    """Build a fresh model, load the checkpoint, and export the weight dict."""
    from deepmd.pt.apumd.entrypoints.freeze import (
        _dp_state_from_zbl,
    )
    from deepmd.pt.apumd.utils.guard import (
        ZBL_MODEL_KEYS,
    )
    from deepmd.pt_expt.apumd.freeze import (
        save_weight_pt_expt,
    )
    from deepmd.pt_expt.apumd.model import (
        build_model,
    )

    state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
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
        state = _dp_state_from_zbl(state)
        for zkey in ZBL_MODEL_KEYS:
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
        _make_qnn_step0_input,
        _require_model_pb,
        _resolve_mod,
        _resolve_qnn_policy,
        _update_config_from_weights,
        _validate_apumd_params,
    )
    from deepmd.pt.apumd.entrypoints.wrap import (
        wrap,
    )

    if step not in ("all", "s1", "s2"):
        raise ValueError(f"Unknown --step {step!r}; expected one of all/s1/s2.")
    del kwargs

    user_input = _validate_apumd_params(FioDic().load(INPUT, {}))
    qnn_policy = _resolve_qnn_policy(user_input)
    # An all-stage restart resumes the CNN, then starts a fresh QNN pass.
    qnn_restart = restart if step == "s2" else None
    run_step0 = qnn_restart is None and qnn_policy["qnn_use_step0"]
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

    config_cnn = os.path.join(_PATH_OUT, "config.npy")
    input_cnn = os.path.join(_PATH_OUT, "train.json")
    weight_cnn = os.path.join(_PATH_OUT, "weight.npy")
    map_cnn = os.path.join(_PATH_OUT, "map.npy")
    model_pb = os.path.join(_PATH_OUT, "model.pb")
    out_cnn = os.path.join(_PATH_OUT, "out.json")
    config_qnn = os.path.join(_PATH_OUT, "config_qnn.npy")
    input_qnn = os.path.join(_PATH_OUT, "train_qnn.json")
    weight_qnn = os.path.join(_PATH_OUT, "weight_qnn.npy")
    out_qnn = os.path.join(_PATH_OUT, "out_qnn.json")
    input_step0 = os.path.join(_PATH_OUT, "train_qnn_step0.json")

    def prepare(qnn: bool) -> dict:
        os.makedirs(_PATH_OUT, exist_ok=True)
        source = (
            FioDic().load(out_cnn, {})
            if qnn and os.path.isfile(out_cnn)
            else user_input
        )
        jdata = _normalized_input(
            source,
            INPUT,
            qnn=qnn,
            qnn_numb_steps=qnn_steps,
            qnn_policy=qnn_policy,
        )
        apumd_cfg.set_ntype(len(jdata["model"]["type_map"]))
        apumd_cfg.save(config_qnn if qnn else config_cnn)
        FioDic().save(input_qnn if qnn else input_cnn, jdata)
        if qnn and run_step0:
            FioDic().save(
                input_step0,
                _make_qnn_step0_input(jdata, _PATH_OUT, qnn_policy["qnn_step0_lr"]),
            )
        return jdata

    def export_stage(jdata: dict, qnn: bool) -> str:
        checkpoint = _require_ckpt(jdata["training"]["save_ckpt"])
        config = config_qnn if qnn else config_cnn
        weight = weight_qnn if qnn else weight_cnn
        _export_weight(jdata["model"], checkpoint, weight, out_qnn if qnn else out_cnn)
        if not qnn:
            _update_config_from_weights(config, weight)
            mapt(apumd_config=config, apumd_weight=weight, apumd_map=map_cnn)
        wrap(
            apumd_config=config,
            apumd_weight=weight,
            apumd_map=map_cnn,
            apumd_model=model_pb,
        )
        _require_model_pb(model_pb)
        log.info("APUMD(pt_expt): packaged checkpoint %s as %s", checkpoint, model_pb)
        return checkpoint

    def prepare_stage(qnn: bool) -> dict:
        jdata = _on_primary(prepare, qnn)
        # Each worker needs its own in-memory configuration and fixed tables.
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            apumd_cfg.init_from_jdata(jdata["apumd"])
        return jdata

    with _training_session(INPUT, user_input):
        latest_cnn = None
        if step in ("s1", "all"):
            jdata = prepare_stage(False)
            _run_pt_expt_training(
                input_file=input_cnn,
                output=out_cnn,
                init_model=init_model,
                restart=restart,
                finetune=finetune,
                skip_neighbor_stat=skip_neighbor_stat,
            )
            latest_cnn = _on_primary(export_stage, jdata, False)

        if step in ("s2", "all") and qnn_steps > 0 and mod != "qnn":
            if latest_cnn is None and qnn_restart is None:
                prefix = (user_input.get("training") or {}).get(
                    "save_ckpt", "model.ckpt"
                )
                latest_cnn = _on_primary(
                    _require_ckpt, os.path.join(_PATH_OUT, os.path.basename(prefix))
                )
            jdata_qnn = prepare_stage(True)
            # Start both passes from the same CNN checkpoint. Step zero's
            # diagnostics and checkpoint are separate from the real fine-tune.
            if run_step0:
                _run_pt_expt_training(
                    input_file=input_step0,
                    output=os.path.join(_PATH_OUT, "out_qnn_step0.json"),
                    init_model=latest_cnn,
                    restart=None,
                    finetune=None,
                    skip_neighbor_stat=qnn_policy["qnn_skip_neighbor_stat"],
                )
            _run_pt_expt_training(
                input_file=input_qnn,
                output=out_qnn,
                init_model=latest_cnn,
                restart=qnn_restart,
                finetune=None,
                skip_neighbor_stat=qnn_policy["qnn_skip_neighbor_stat"],
            )
            _on_primary(export_stage, jdata_qnn, True)
    log.info("APUMD(pt_expt): training completed.")
