# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import Path

import numpy as np
import pytest
import torch

from deepmd.pt.apumd.entrypoints.mapt import (
    MapTable,
)

# source/tests/pt/__init__.py pins the default device to an invalid cuda ordinal
# on purpose; the mapt builder creates tensors without an explicit device.
try:
    torch.set_default_device("cpu")
except Exception:
    pass

# 1.1.2.0 APUMD golden carried next to this file (self-contained fixture:
# the upstream nvnmd copy of config_v1_cnn.npy is a different config).
REF_DIR = Path(__file__).resolve().parent / "apumd" / "ref"
CONFIG = str(REF_DIR / "config_v1_cnn.npy")
WEIGHT = str(REF_DIR / "weight_v1_cnn.npy")


def test_mapt_init_only(tmp_path):
    obj = MapTable(CONFIG, WEIGHT, str(tmp_path / "map.npy"))
    assert obj is not None


def test_cal_coef4_shape(tmp_path):
    obj = MapTable(CONFIG, WEIGHT, str(tmp_path / "map.npy"))
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    dy = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    coef = obj.cal_coef4([[0.0, 2.0, 1.0, 0, 2]], x, y, dy)
    assert coef.shape[1] == 4


def test_mapt_build_map_matches_tf_reference_map(tmp_path):
    """The PT mapping table must stay TF-identical."""
    pytest.importorskip("tensorflow")
    from deepmd.tf.apumd.entrypoints.mapt import (
        MapTable as TfMapTable,
    )

    pt_map = MapTable(CONFIG, WEIGHT, str(tmp_path / "map_pt.npy")).build_map()
    tf_map = TfMapTable(CONFIG, WEIGHT, str(tmp_path / "map_tf.npy")).build_map()
    assert sorted(pt_map) == sorted(tf_map)
    for key in ("s", "h", "g", "k", "gt", "t_ebd"):
        np.testing.assert_allclose(pt_map[key], tf_map[key], rtol=1e-6, atol=1e-7)


def test_mapt_mapping2_matches_tf_reference_subset(tmp_path):
    obj = MapTable(CONFIG, WEIGHT, str(tmp_path / "map.npy"))
    mapt = obj.build_map()

    # Same sampling strategy as the TF test; the recorded values below were
    # produced by the frozen TF ``MapTable.mapping2`` on these exact fixtures
    # (PT and TF agree to within a denormal on ``s`` and exactly on ``g``).
    n = 32
    x = np.reshape(np.arange(n) / n * (8.0**2), [-1, 1])
    pred_s = obj.mapping2(x, {"s": mapt["s"]}, mapt["cfg_u2s"])
    pred_s = np.reshape(pred_s["s"], [-1])
    ref_s_head = np.array(
        [
            0.0,
            0.69134998,
            0.45785928,
            0.34171343,
            0.26584792,
            0.21056819,
            0.16802216,
            0.13427377,
        ],
        dtype=np.float64,
    )
    np.testing.assert_almost_equal(pred_s[:8], ref_s_head, decimal=6)

    n = 4
    x = np.reshape(np.arange(n) / n * 16, [-1, 1])
    pred_g = obj.mapping2(x, {"g": mapt["g"]}, mapt["cfg_s2g"])
    pred_g = np.reshape(pred_g["g"], [-1])
    ref_g_head = np.array(
        [
            -2.07704735,
            -0.97189045,
            0.62244892,
            0.13949502,
            -2.37506485,
            0.87449265,
            0.45126199,
            1.25518513,
        ],
        dtype=np.float64,
    )
    np.testing.assert_almost_equal(pred_g[:8], ref_g_head, decimal=6)
