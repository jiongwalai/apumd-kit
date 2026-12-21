# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for the s-range hardening.

``get_s_range`` must reject a dmin outside the switch-function domain —
``r2s`` returns 0 there and the s range would collapse, leaving the whole
s->G table mismatched.
"""

from __future__ import annotations

import numpy as np
import pytest

from deepmd.pt.apumd.utils.config import (
    ApumdConfig,
)


def _cfg(dmin: float) -> ApumdConfig:
    from deepmd.pt.apumd.data.data import (
        jdata_deepmd_input,
    )

    cfg = ApumdConfig(jdata_deepmd_input["apumd"].copy())
    cfg.init_from_jdata(
        {
            "version": 1,
            "max_nnei": 128,
            "fea_size": 32,
            "net_size": 128,
            "config_file": "config.npy",
            "weight_file": "weight.npy",
            "map_file": "map.npy",
            "enable": True,
        }
    )
    cfg.init_from_deepmd_input(
        {
            "descriptor": {"sel": 128, "rcut": 6.0, "rcut_smth": 0.5},
            "fitting_net": {},
            "type_map": ["O", "H", "Ag", "I"],
        }
    )
    cfg.init_train_mode("cnn")
    cfg.dscp["dmin"] = dmin
    cfg.dscp["smin"] = -2
    cfg.set_ntype(4)
    return cfg


def test_get_s_range_rejects_dmin_beyond_rcut():
    cfg = _cfg(dmin=7.0)  # 7.0 A > rcut 6.0
    davg = np.zeros((4, 4))
    dstd = np.ones((4, 4)) * 0.03
    with pytest.raises(ValueError, match="switch-function domain"):
        cfg.get_s_range(davg, dstd)


def test_get_s_range_rejects_tiny_dmin():
    cfg = _cfg(dmin=0.005)  # <= 0.01 A: r2s returns 0
    davg = np.zeros((4, 4))
    dstd = np.ones((4, 4)) * 0.03
    with pytest.raises(ValueError, match="switch-function domain"):
        cfg.get_s_range(davg, dstd)


def test_get_s_range_ok_in_domain():
    cfg = _cfg(dmin=1.1)
    davg = np.full((4, 4), -0.008)
    dstd = np.full((4, 4), 0.033)
    cfg.get_s_range(davg, dstd)
    assert cfg.dscp["smax"] > cfg.dscp["smin"]
