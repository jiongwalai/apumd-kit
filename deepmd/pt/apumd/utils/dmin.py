# SPDX-License-Identifier: LGPL-3.0-or-later
"""``dmin`` resolution rules shared by config generation and map building.

Two independent places consume ``dscp.dmin`` and both must stay identical to
the frozen TF implementation:

* config generation (TF ``check_switch_range``,
  ``deepmd/tf/apumd/descriptor/se_atten.py:34``) decides which value is
  written into ``config.npy``;
* map building (TF ``mapt``, ``deepmd/tf/apumd/entrypoints/mapt.py:375``)
  converts ``dmin`` into the lower clamp of the ``r`` grid.

The module is torch free so both rules can be tested without PyTorch.
"""

from __future__ import annotations

#: values below this are meaningless (frozen TF graphs store 0)
DMIN_EPS = 1e-6
#: above this distance the ``r`` clamp is saturated (``mapt`` discontinuity)
DMIN_CLAMP_MAX = 0.5


def resolve_aligned_dmin(
    weight: dict,
    rcut_smth: float,
    min_dist_from_data: float | None = None,
) -> tuple[float | None, str]:
    """Resolve ``dscp.dmin`` with the TF priority order.

    Priority (TF ``check_switch_range``):

    1. ``train_attr/min_nbor_dist`` graph node, i.e. the real data statistics
       collected during training.  The PT backend has no frozen TF graph, so
       the caller passes the value in ``min_dist_from_data`` when it is known.
    2. ``weight["train_attr.min_nbor_dist"]``.  Values below :data:`DMIN_EPS`
       are useless, so ``rcut_smth`` is used instead.
    3. Neither source exists: return ``None`` and leave ``dscp.dmin``
       untouched (the template default ``0``).

    Returns
    -------
    (dmin, source)
        ``dmin`` is ``None`` when nothing may be written; ``source`` is a short
        tag for logging (``graph``, ``weight``, ``rcut_smth`` or ``missing``).
    """
    if min_dist_from_data is not None:
        return float(min_dist_from_data), "graph"
    if "train_attr.min_nbor_dist" in weight.keys():
        min_dist = float(weight["train_attr.min_nbor_dist"])
        if min_dist < DMIN_EPS:
            return float(rcut_smth), "rcut_smth"
        return min_dist, "weight"
    return None, "missing"


def clamp_min_dist(dscp: dict, weight: dict) -> float:
    """Return the TF ``r__`` lower bound used by the map table.

    ``dmin > 1e-6`` wins, else ``weight["train_attr.min_nbor_dist"]``, else
    ``rcut_smth``; the result is then squeezed with TF's non continuous
    ``0.5 if min_dist > 0.5 else min_dist - 0.1`` rule.
    """
    rmin = float(dscp["rcut_smth"])
    min_dist = rmin
    if "train_attr.min_nbor_dist" in weight.keys():
        min_dist = float(weight["train_attr.min_nbor_dist"])
    dmin = float(dscp.get("dmin", 0.0) or 0.0)
    if dmin > DMIN_EPS:
        min_dist = dmin
    return DMIN_CLAMP_MAX if (min_dist > DMIN_CLAMP_MAX) else (min_dist - 0.1)
