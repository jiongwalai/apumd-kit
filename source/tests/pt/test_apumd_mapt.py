# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np

from deepmd.pt.apumd.entrypoints.mapt import (
    MapTable,
)


def test_mapt_init_only():
    # smoke test for object construction; full reference parity is covered by integration tests.
    obj = MapTable(
        "source/tests/tf/apumd/ref/config_v0_cnn.npy",
        "source/tests/tf/apumd/ref/weight_v0_cnn.npy",
        "source/tests/tf/apumd/out/map_v0_cnn_pt.npy",
    )
    assert obj is not None


def test_cal_coef4_shape():
    obj = MapTable(
        "source/tests/tf/apumd/ref/config_v0_cnn.npy",
        "source/tests/tf/apumd/ref/weight_v0_cnn.npy",
        "source/tests/tf/apumd/out/map_v0_cnn_pt.npy",
    )
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    dy = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    coef = obj.cal_coef4([[0.0, 2.0, 1.0, 0, 2]], x, y, dy)
    assert coef.shape[1] == 4


def test_mapt_mapping2_matches_tf_reference_subset():
    obj = MapTable(
        "source/tests/tf/apumd/ref/config_v0_cnn.npy",
        "source/tests/tf/apumd/ref/weight_v0_cnn.npy",
        "source/tests/tf/apumd/out/map_v0_cnn_pt.npy",
    )
    mapt = obj.build_map()

    # Same sampling strategy as TF test, but compare a compact subset.
    n = 32
    x = np.reshape(np.arange(n) / n * (8.0**2), [-1, 1])
    pred_s = obj.mapping2(x, {"s": mapt["s"]}, mapt["cfg_u2s"])
    pred_s = np.reshape(pred_s["s"], [-1])
    ref_s_head = np.array(
        [
            -0.36629248,
            11.73139954,
            7.64562607,
            5.61323166,
            4.28568649,
            3.31836700,
            2.57386971,
            1.98331738,
        ],
        dtype=np.float64,
    )
    np.testing.assert_almost_equal(pred_s[:8], ref_s_head, decimal=8)

    n = 4
    x = np.reshape(np.arange(n) / n * 16, [-1, 1])
    pred_g = obj.mapping2(x, {"g": mapt["g"]}, mapt["cfg_s2g"])
    pred_g = np.reshape(pred_g["g"], [-1])
    ref_g_head = np.array(
        [
            -2.07704735,
            -0.97188997,
            0.62244987,
            0.13949633,
            -2.37506294,
            0.87449265,
            0.45126176,
            1.25518703,
        ],
        dtype=np.float64,
    )
    np.testing.assert_almost_equal(pred_g[:8], ref_g_head, decimal=8)
