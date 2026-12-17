# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.pt.apumd.entrypoints.mapt import (
    MapTable,
)

pytestmark = pytest.mark.usefixtures("apumd_runtime")

TF_DIR = Path(__file__).resolve().parents[1] / "tf"
# The v1 weights are shared with NVNMD, but APUMD has its own configuration.
CONFIG = str(TF_DIR / "apumd" / "ref" / "config_v1_cnn.npy")
WEIGHT = str(TF_DIR / "nvnmd" / "ref" / "weight_v1_cnn.npy")


def test_mapt_init_only(tmp_path: Path):
    # smoke test for object construction; full reference parity is covered by integration tests.
    obj = MapTable(CONFIG, WEIGHT, str(tmp_path / "map.npy"))
    assert obj is not None


def test_cal_coef4_shape(tmp_path: Path):
    obj = MapTable(CONFIG, WEIGHT, str(tmp_path / "map.npy"))
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    dy = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    coef = obj.cal_coef4([[0.0, 2.0, 1.0, 0, 2]], x, y, dy)
    assert coef.shape[1] == 4


def test_mapt_mapping2_matches_tf_reference_subset(tmp_path: Path):
    obj = MapTable(CONFIG, WEIGHT, str(tmp_path / "map.npy"))
    mapt = obj.build_map()

    # Reference values sampled by TF MapTable.mapping2 from map_v1_cnn.npy.
    n = 32
    x = np.reshape(np.arange(n) / n * (8.0**2), [-1, 1])
    pred_s = obj.mapping2(x, {"s": mapt["s"]}, mapt["cfg_u2s"])
    pred_s = np.reshape(pred_s["s"], [-1])
    ref_s_head = np.array(
        [
            0.0,
            0.691349983215332,
            0.4578592777252197,
            0.34171342849731445,
            0.26584792137145996,
            0.21056818962097168,
            0.16802215576171875,
            0.13427376747131348,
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
            -2.077047348022461,
            -0.9718904495239258,
            0.6224489212036133,
            0.13949501514434814,
            -2.3750648498535156,
            0.8744926452636719,
            0.4512619972229004,
            1.2551851272583008,
        ],
        dtype=np.float64,
    )
    np.testing.assert_almost_equal(pred_g[:8], ref_g_head, decimal=8)
