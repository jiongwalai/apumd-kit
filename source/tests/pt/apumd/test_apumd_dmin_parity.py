# SPDX-License-Identifier: LGPL-3.0-or-later
"""``dmin`` priority parity with TF.

The PT APUMD package imports PyTorch. The rules are
compared against ``deepmd/tf/apumd/descriptor/se_atten.py:34``
(``check_switch_range``) and ``deepmd/tf/apumd/entrypoints/mapt.py:375``.
"""

import numpy as np
import pytest

pytest.importorskip("torch")

from deepmd.pt.apumd.entrypoints.train import (
    _aligned_dmin,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.dmin import (
    clamp_min_dist,
)

RCUT_SMTH = 0.5


@pytest.fixture
def restore_dmin():
    old = apumd_cfg.dscp.get("dmin", 0.0)
    yield
    apumd_cfg.dscp["dmin"] = old


def test_aligned_dmin_graph_statistics_win():
    """Branch 1: the real data statistics (graph node) have top priority."""
    assert _aligned_dmin({}, RCUT_SMTH, min_dist_from_data=0.71) == (0.71, "graph")
    weight = {"train_attr.min_nbor_dist": 0.9}
    assert _aligned_dmin(weight, RCUT_SMTH, min_dist_from_data=0.71) == (
        0.71,
        "graph",
    )


def test_aligned_dmin_weight_value():
    """Branch 2: weight ``train_attr.min_nbor_dist`` when it is meaningful."""
    assert _aligned_dmin({"train_attr.min_nbor_dist": 0.93}, RCUT_SMTH) == (
        0.93,
        "weight",
    )


def test_aligned_dmin_weight_zero_falls_back_to_rcut_smth():
    """Branch 3: every frozen TF graph stores 0, which is not a distance."""
    assert _aligned_dmin({"train_attr.min_nbor_dist": 0.0}, RCUT_SMTH) == (
        RCUT_SMTH,
        "rcut_smth",
    )
    assert _aligned_dmin({"train_attr.min_nbor_dist": 1e-9}, RCUT_SMTH) == (
        RCUT_SMTH,
        "rcut_smth",
    )


def test_aligned_dmin_missing_keeps_config():
    """Branch 4: no source at all -> dscp.dmin stays untouched."""
    assert _aligned_dmin({}, RCUT_SMTH) == (None, "missing")


def test_apply_min_nbor_dist(restore_dmin):
    apumd_cfg.dscp["dmin"] = 0.0
    # An explicit empty weight dict keeps this independent of whatever weight
    # file the global config currently holds; ``None`` means "use self.weight".
    assert apumd_cfg.apply_min_nbor_dist({}) is None
    assert apumd_cfg.dscp["dmin"] == 0.0
    assert apumd_cfg.apply_min_nbor_dist(graph_value=0.42) == pytest.approx(0.42)
    assert apumd_cfg.dscp["dmin"] == pytest.approx(0.42)


@pytest.mark.parametrize(
    ("dscp", "weight", "expected"),
    [
        # dmin > 1e-6 wins over the weight statistic
        ({"rcut_smth": 0.5, "dmin": 0.31}, {"train_attr.min_nbor_dist": 0.0}, 0.21),
        # no weight entry -> rcut_smth
        ({"rcut_smth": 0.5, "dmin": 0.0}, {}, 0.4),
        # weight statistic kept verbatim when dmin is not set
        ({"rcut_smth": 0.5, "dmin": 0.0}, {"train_attr.min_nbor_dist": 0.3}, 0.2),
        # 0 stays 0 (TF clamps r to [-0.1, rmax] here)
        ({"rcut_smth": 0.5, "dmin": 0.0}, {"train_attr.min_nbor_dist": 0.0}, -0.1),
    ],
)
def test_clamp_min_dist_branches(dscp, weight, expected):
    assert clamp_min_dist(dscp, weight) == pytest.approx(expected)


def test_clamp_min_dist_half_boundary():
    """``min_dist > 0.5`` is strict, so exactly 0.5 becomes 0.4 (TF quirk)."""
    assert clamp_min_dist({"rcut_smth": 0.5, "dmin": 0.5}, {}) == pytest.approx(0.4)
    assert clamp_min_dist({"rcut_smth": 0.5, "dmin": 0.5000001}, {}) == pytest.approx(
        0.5
    )
    assert clamp_min_dist(
        {"rcut_smth": 0.5, "dmin": 0.0}, {"train_attr.min_nbor_dist": 0.8}
    ) == pytest.approx(0.5)


def test_clamp_min_dist_ignores_empty_dmin_tuple():
    """Configs written before dmin was resolved may store ``()``."""
    dscp = {"rcut_smth": 0.5, "dmin": ()}
    assert np.isfinite(clamp_min_dist(dscp, {"train_attr.min_nbor_dist": 0.3}))
    assert clamp_min_dist(dscp, {"train_attr.min_nbor_dist": 0.3}) == pytest.approx(0.2)
