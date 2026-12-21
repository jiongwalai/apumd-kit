# SPDX-License-Identifier: LGPL-3.0-or-later
"""pt_expt module-path <-> APUMD weight-key mapping.

The APUMD device pipeline (mapt/wrap, inherited from the TF/nvnmd lineage)
consumes a standardized weight dict (``filter_type_all.matrix_1``,
``layer_0.matrix``, ``type_embed_net.matrix_1``, ...).  The PT backend maps
its module tree through ``deepmd.pt.apumd.entrypoints.freeze.convert_pt_name_to_apumd``;
this module is the pt_expt counterpart.  dpmodel network modules name their
parameters ``w``/``b``/``idt`` (instead of the PT ``matrix``/``bias``) and
register the per-type nets of a ``NetworkCollection`` under both
``_networks.<key>`` (plain list) and ``_module_networks.<key>`` (module
registry), so the patterns are re-derived against the pt_expt registry layout
and validated against
:func:`deepmd.pt.apumd.entrypoints.freeze.check_weight_keys`.
"""

from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

# dpmodel NetworkCollection registers each per-type net twice: once in the
# plain-python ``_networks`` list and once in the ``_module_networks``
# registry.  Both patterns therefore map to the same APUMD key; the export
# loop keeps the first hit and the duplicate is dropped.
_NET_IDX = r"(?:_module_networks|_networks)\.[^.]+"


def convert_ptexpt_name_to_apumd(name: str) -> str | None:
    """Map a pt_expt state-dict key to the APUMD weight namespace.

    Returns ``None`` for keys that carry no device weight (optimizer state,
    EMA copies, bookkeeping buffers other than the ones the device pack
    consumes).
    """
    norm = name.replace("/", ".")
    # Descriptor statistics
    if ("descriptor" in norm) and (norm.endswith(".mean") or norm.endswith(".davg")):
        return "descrpt_attr.t_avg"
    if ("descriptor" in norm) and (norm.endswith(".stddev") or norm.endswith(".dstd")):
        return "descrpt_attr.t_std"
    if "bias_atom_e" in norm:
        return "fitting_attr.t_bias_atom_e"
    if norm.endswith(".fparam_avg"):
        return "fitting_attr.t_fparam_avg"
    if norm.endswith(".fparam_inv_std"):
        return "fitting_attr.t_fparam_istd"
    # V1 type embedding network (TypeEmbedNet embedding_net)
    m = re.search(r"type_embedding.*embedding_net.*layers\.(\d+)\.(w|b|idt)$", norm)
    if m is not None:
        ll = int(m.group(1)) + 1
        what = {"w": "matrix", "b": "bias", "idt": "idt"}[m.group(2)]
        return f"type_embed_net.{what}_{ll}"
    # Descriptor strip embedding networks (se_atten strip mode -> two_side_ebd)
    m = re.search(
        rf"descriptor.*embeddings_strip\.{_NET_IDX}\.layers\.(\d+)\.(w|b|idt)$",
        norm,
    )
    if m is not None:
        ll = int(m.group(1)) + 1
        what = {"w": "matrix", "b": "bias", "idt": "idt"}[m.group(2)]
        if what == "idt":
            return f"filter_type_all.idt_{ll}_two_side_ebd"
        return f"filter_type_all.{what}_{ll}_two_side_ebd"
    # Descriptor embedding networks (one-sided filter net; APUMD v1 shares a
    # single filter across types, so the type key is dropped)
    m = re.search(
        rf"descriptor.*embeddings\.{_NET_IDX}\.layers\.(\d+)\.(w|b|idt)$",
        norm,
    )
    if m is not None:
        ll = int(m.group(1)) + 1
        what = {"w": "matrix", "b": "bias", "idt": "idt"}[m.group(2)]
        if what == "idt":
            return f"filter_type_all.idt_{ll}"
        return f"filter_type_all.{what}_{ll}"
    # Fitting network layers
    m = re.search(rf"fitting.*nets\.{_NET_IDX}\.layers\.(\d+)\.(w|b|idt)$", norm)
    if m is not None:
        ll = int(m.group(1))
        what = {"w": "matrix", "b": "bias", "idt": "idt"}[m.group(2)]
        from deepmd.pt.apumd.entrypoints.freeze import (
            _nlayer,
        )
        from deepmd.pt.apumd.utils.config import (
            apumd_cfg,
        )

        nlayer_fit = _nlayer(
            apumd_cfg.fitn.get("nlayer_fit"),
            apumd_cfg.fitn.get("neuron", []),
            default_offset=1,
        )
        if ll >= nlayer_fit - 1:
            if what == "idt":
                return None
            return f"final_layer.{what}"
        return f"layer_{ll}.{what}"
    return None
