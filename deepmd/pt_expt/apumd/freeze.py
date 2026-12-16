# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD weight export for the pt_expt backend.

Builds the standardized APUMD weight dict (the namespace the TF/nvnmd-lineage
mapt/wrap pipeline consumes) from a pt_expt model's state dict, then applies
the same v1 compatibility shims as the PT backend
(:func:`deepmd.pt.apumd.entrypoints.freeze.save_weight_pt`); those shims are
key-name based and therefore backend-agnostic.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from deepmd.pt.apumd.entrypoints.freeze import (
    attach_bias_atom_e,
    attach_min_nbor_dist,
    apply_v1_tweight_compat,
    apply_v1_two_side_ebd_compat,
    check_weight_keys,
)
from deepmd.pt.apumd.utils.fio import (
    FioDic,
)
from deepmd.pt_expt.apumd.keys import (
    convert_ptexpt_name_to_apumd,
)

log = logging.getLogger(__name__)


def save_weight_pt_expt(model, file_name: str = "apumd/weight.npy") -> dict:  # noqa: ANN001
    """Export the APUMD weight dict of a pt_expt model.

    Parameters
    ----------
    model
        The pt_expt energy model (DP model, or the DP sub-model of a ZBL
        composite after the caller rewrote the keys).
    file_name
        Output ``*.npy`` path.

    Returns
    -------
    dict
        The weight dict that was saved.
    """
    state = model.state_dict()
    dic: dict[str, np.ndarray] = {}
    for name, param in state.items():
        key = convert_ptexpt_name_to_apumd(name)
        if key is None:
            continue
        arr = param.detach().cpu().numpy()
        # Reshape descriptor statistics from (ntype, nnei, 4) -> (ntype, nnei*4)
        # to match the TF weight format expected by mapt.py.
        if key in ("descrpt_attr.t_avg", "descrpt_attr.t_std") and arr.ndim == 3:
            arr = arr.reshape(arr.shape[0], -1)
        dic.setdefault(key, arr)
    attach_bias_atom_e(state, dic)
    apply_v1_tweight_compat(dic)
    apply_v1_two_side_ebd_compat(dic)
    attach_min_nbor_dist(model, dic)
    missing = check_weight_keys(dic)
    if missing:
        log.warning(
            "APUMD(pt_expt): weight export is missing %d required key(s): %s",
            len(missing),
            ", ".join(missing[:20]),
        )
    FioDic().save(file_name, dic)
    return dic
