# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD model construction for the pt_expt backend.

Derives the pt_expt model config from the ``apumd`` block (same discipline as
the PT backend: the apumd block is authoritative, the user model block only
contributes ``type_map`` and the optional ZBL short-range table keys), builds
the model through the pt_expt registry, and installs the APUMD descriptor
hooks.  The APUMD rules enforced here mirror
``deepmd/pt/apumd/utils/guard.py``: ``se_atten`` (dpa1) descriptor with
``attn_layer=0`` (embedding net only), ``axis_neuron=4``, one-sided strip
type embedding, ``tanh`` descriptor activation, ``tanh4`` fitting activation
with ``resnet_dt=False``.
"""

from __future__ import annotations

import copy
import logging
import os
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.pt.apumd.utils.config import (
    ApumdConfig,
    apumd_cfg,
)
from deepmd.pt.apumd.utils.guard import (
    ZBL_MODEL_KEYS,
    check_apumd_block,
    check_user_model,
    finalize_apumd_model,
    validate_apumd_model,
)
from deepmd.utils.argcheck_apumd import (
    validate_apumd_target_type_map,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )

    import torch

log = logging.getLogger(__name__)


def derive_apumd_model(
    user_input: dict,
    input_file: str,
) -> tuple[dict, dict, str, str, list[str], int]:
    """Derive the pt_expt APUMD model config from a user input.

    Parameters
    ----------
    user_input
        The raw user input dict (``apumd``/``model``/``training`` blocks).
    input_file
        Path the input was loaded from; relative ZBL table paths resolve
        against its directory.

    Returns
    -------
    model_cfg
        The ``model`` block for the pt_expt trainer (ZBL keys merged in when
        the user requested a short-range table).
    apumd_block
        The merged, schema-valid ``apumd`` block (already fed into
        ``apumd_cfg``).
    rcut, rcut_smth
        The cutoff values.
    type_map
        The type map.
    max_nnei
        ``apumd.max_nnei``.
    """
    from deepmd.pt.apumd.entrypoints.train import (
        _merge_apumd_block,
    )

    user_model = dict(user_input.get("model") or {})
    user_apumd = dict(user_input.get("apumd") or {})

    # rcut/rcut_smth/type_map are read from the apumd block; an
    # already-normalized input (the s1 out.json that s2 re-reads) carries them
    # in the derived model block instead, since normalization pops them from
    # the apumd block.  Same fallback as the PT backend.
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
        type_map = user_model.get("type_map") or []
    if not type_map:
        log.warning("APUMD: no type_map given (apumd.type_map/model.type_map)")
    validate_apumd_target_type_map(type_map)

    check_user_model(user_model, target_type_map=type_map)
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
    apumd_block["config_file"] = os.path.join("apumd", "config.npy")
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
    validate_apumd_model(model_cfg, max_nnei=max_nnei)

    if "use_srtab" in zbl_keys:
        tab = zbl_keys["use_srtab"]
        if not os.path.isabs(tab):
            tab = os.path.join(os.path.dirname(os.path.abspath(input_file)), tab)
        if not os.path.isfile(tab):
            raise FileNotFoundError(f"model.use_srtab table not found: {tab}")
        zbl_keys["use_srtab"] = tab
        rmin = float(zbl_keys.get("sw_rmin", 0.0))
        rmax = float(zbl_keys.get("sw_rmax", 0.0))
        if not (0 < rmin < rmax < float(rcut)):
            raise ValueError(
                "ZBL switch must satisfy 0 < sw_rmin < sw_rmax < apumd.rcut; "
                f"got sw_rmin={rmin}, sw_rmax={rmax}, rcut={rcut}"
            )
        model_cfg.update(zbl_keys)
        log.info(
            "APUMD(pt_expt): ZBL composite model enabled (table %s, switch "
            "%.2f-%.2f A, smin_alpha %s)",
            zbl_keys["use_srtab"],
            rmin,
            rmax,
            zbl_keys.get("smin_alpha", 0.1),
        )
    return (
        model_cfg,
        apumd_block,
        float(rcut),
        float(rcut_smth),
        list(type_map),
        max_nnei,
    )


def build_model(model_cfg: dict):  # noqa: ANN201
    """Build the pt_expt model and install the APUMD descriptor hooks."""
    from deepmd.pt_expt.model.get_model import (
        get_model,
    )

    validate_apumd_model(model_cfg)
    model = get_model(copy.deepcopy(model_cfg))
    install_apumd_hooks(model)
    return model


def _qnn_layer_call(
    layer: Any,
    x: torch.Tensor,
    *,
    ntavc: int,
    numb_fparam: int,
    is_final: bool,
    nbit_data_fl: int,
    nbit_short_fl: int,
) -> torch.Tensor:
    """Use the shared PT arithmetic with PT-Expt's registered parameters."""
    from deepmd.pt.apumd.fit.ener import (
        apumd_fitting_layer_forward,
    )

    return apumd_fitting_layer_forward(
        x,
        layer.w,
        layer.b,
        ntavc=ntavc,
        numb_fparam=numb_fparam,
        tweight=None,
        is_final=is_final,
        has_act=not is_final,
        quantize_fitting=True,
        nbit_data_fl=nbit_data_fl,
        nbit_short_fl=nbit_short_fl,
        idt=layer.idt,
        resnet=layer.resnet,
    )


def install_qnn_training_hooks(models: Iterable[Any], apumd: dict) -> None:
    """Bind the input's QNN settings even outside the staged training CLI."""
    cfg = ApumdConfig(apumd)
    if not cfg.map:
        raise ValueError(f"APUMD QNN requires a nonempty map_file: {cfg.map_file}")
    for model in models:
        install_apumd_hooks(model, cfg=cfg)


def install_qnn_descriptors(model: Any, *, cfg: ApumdConfig = apumd_cfg) -> None:
    """Pin the learned branch (including ZBL) to the quantized nlist lower."""
    from deepmd.pt.apumd.descriptor.se_atten import (
        snapshot_descriptor_tables,
    )
    from deepmd.pt_expt.descriptor.dpa1 import (
        DescrptDPA1,
    )

    for module in model.modules():
        if isinstance(module, DescrptDPA1):
            if not getattr(module, "_apumd_quantize_descriptor", False):
                module._apumd_tables = snapshot_descriptor_tables(cfg)
                module._apumd_quantize_descriptor = True
            module.disable_graph_lower()
            if cfg.restore_descriptor:
                module.requires_grad_(False)


def install_apumd_hooks(model: Any, *, cfg: ApumdConfig = apumd_cfg) -> None:
    """Install the CNN switch or the model-local QNN descriptor and fitting."""
    from deepmd.pt_expt.apumd.descriptor import (
        install_cnn_switch_shim,
    )

    quantize_descriptor = cfg.enable and cfg.quantize_descriptor
    quantize_fitting = cfg.enable and cfg.quantize_fitting_net
    if quantize_descriptor:
        install_qnn_descriptors(model, cfg=cfg)
    if quantize_fitting:
        from deepmd.pt_expt.utils.network import (
            FittingNet,
        )

        # Include the learned branch of a composite ZBL model.
        for module in model.modules():
            if isinstance(module, FittingNet):
                # GeneralFitting runs call_until_last and call_last separately.
                # Bind each instance's call without replacing its parameters
                # or changing the state-dict keys used by the CNN checkpoint.
                for i, layer in enumerate(module.layers):
                    first = i == 0 and cfg.version == 1
                    layer.call = partial(
                        _qnn_layer_call,
                        layer,
                        ntavc=int(cfg.fitn["NTAVC"]) if first else 0,
                        numb_fparam=cfg.numb_fparam if first else 0,
                        is_final=i == len(module.layers) - 1,
                        nbit_data_fl=int(cfg.nbit["NBIT_FIT_DATA_FL"]),
                        nbit_short_fl=int(cfg.nbit["NBIT_FIT_SHORT_FL"]),
                    )
    if quantize_descriptor:
        return
    descriptor = _get_descriptor(model)
    if descriptor is not None:
        install_cnn_switch_shim(descriptor)


def _get_descriptor(model: Any) -> Any:
    atomic = getattr(model, "atomic_model", None)
    if atomic is None and hasattr(model, "model"):
        atomic = getattr(model.model, "atomic_model", None)
    if atomic is None:
        return None
    if hasattr(atomic, "descriptor"):
        return atomic.descriptor
    return None
