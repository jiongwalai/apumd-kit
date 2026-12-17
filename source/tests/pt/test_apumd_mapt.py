# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("apumd_runtime")

REF_DIR = Path(__file__).resolve().parents[1] / "tf" / "nvnmd" / "ref"


@pytest.fixture
def map_table(tmp_path: Path):
    """Use the version 1 APUMD fixture and write to a private output path."""
    from deepmd.pt.apumd.entrypoints.mapt import (
        MapTable,
    )

    return MapTable(
        str(REF_DIR / "config_v1_cnn.npy"),
        str(REF_DIR / "weight_v1_cnn.npy"),
        str(tmp_path / "map.npy"),
    )


def test_mapt_init_only(map_table):
    obj = map_table
    assert obj is not None


def test_cal_coef4_shape(map_table):
    obj = map_table
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    dy = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    coef = obj.cal_coef4([[0.0, 2.0, 1.0, 0, 2]], x, y, dy)
    assert coef.shape[1] == 4


def test_mapt_mapping2_matches_tf_reference_subset(map_table):
    obj = map_table
    mapt = obj.build_map()

    # Samples from TF MapTable.mapping2 on the version 1 CNN fixture.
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
    np.testing.assert_almost_equal(pred_s[:8], ref_s_head, decimal=8)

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
    np.testing.assert_almost_equal(pred_g[:8], ref_g_head, decimal=8)


def test_s2g_reference_batches_keep_both_derivatives(map_table, monkeypatch):
    """All columns, including the last partial batch, retain float64 values."""
    table = map_table
    table.shift_Gs = 0
    samples = np.linspace(-0.5, 1.5, 11, dtype=np.float64)[:, None]
    expected = table._run_s2g_batch(samples)
    original = table._run_s2g_batch
    sizes = []

    def record_batch(rows):
        sizes.append(len(rows))
        return original(rows)

    monkeypatch.setattr(table, "_run_s2g_batch", record_batch)
    monkeypatch.setenv("APUMD_MAP_S2G_BATCH", "4")
    actual = table._run_s2g_reference(samples)
    assert sizes == [4, 4, 3]
    np.testing.assert_array_equal(actual["s"], samples)
    for key in ("g", "g_grad", "g_grad_grad"):
        assert all(array.dtype == np.float64 for array in actual[key])
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-12)

    monkeypatch.setenv("APUMD_MAP_S2G_BATCH", "0")
    with pytest.raises(ValueError, match="APUMD_MAP_S2G_BATCH must be positive"):
        table._run_s2g_reference(samples)
