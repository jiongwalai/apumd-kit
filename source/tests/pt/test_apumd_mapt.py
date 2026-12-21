# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import Path

import numpy as np
import pytest

from deepmd.pt.apumd.entrypoints.mapt import (
    MapTable,
)

pytestmark = pytest.mark.usefixtures("apumd_runtime")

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


def test_s2g_checks_the_rounded_table_endpoint(tmp_path, monkeypatch):
    from deepmd.pt.apumd.utils.config import (
        apumd_cfg,
    )

    table = MapTable(CONFIG, WEIGHT, str(tmp_path / "map.npy"))
    table.shift_Gs = 0
    monkeypatch.delenv("APUMD_ALLOW_SRANGE_OVERFLOW", raising=False)
    apumd_cfg.dscp.update(smin=0.0, smax=32.0)
    with pytest.raises(ValueError, match=r"upper bound 31\.99609375"):
        table.run_s2g(with_reference=False)

    apumd_cfg.dscp["smax"] = 32.0 - 1.0 / 256
    grid, _ = table.run_s2g(with_reference=False)
    assert grid["s"][-1, 0] == apumd_cfg.dscp["smax"]


def test_s2g_reference_batches_keep_both_derivatives(tmp_path, monkeypatch):
    """All columns, including the last partial batch, retain float64 values."""
    table = MapTable(CONFIG, WEIGHT, str(tmp_path / "map.npy"))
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
