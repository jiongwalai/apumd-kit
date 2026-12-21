# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve APUMD neighbor statistics before sampling the s-to-G grid."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.pt.apumd.entrypoints.mapt import (
    MapTable,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.op import (
    r2s,
)


@pytest.fixture
def mapping(tmp_path, monkeypatch):
    """Start with a template range and no neighbor-distance statistic."""
    ref = Path(__file__).resolve().parent / "ref" / "config_v1_cnn.npy"
    config = np.load(ref, allow_pickle=True)[0]
    config["dscp"].update(dmin=0.0, smin=-2.0, smax=14.0, rcut_smth=0.5, rcut=6.0)
    monkeypatch.chdir(tmp_path)
    np.save("config.npy", [config])
    weights = {
        "descrpt_attr.t_avg": np.zeros((2, 4)),
        "descrpt_attr.t_std": np.ones((2, 4)),
    }
    np.save("weight.npy", [weights])
    table = MapTable("config.npy", "weight.npy", "map.npy")
    # Stop at the sampling boundary without evaluating a full embedding grid.
    monkeypatch.setattr(table, "_run_s2g_batch", lambda samples: {})
    return table


@pytest.mark.parametrize("force", [False, True])
def test_mapping_rejects_unresolved_dmin(mapping, force: bool) -> None:
    if force:
        apumd_cfg.dscp["smin"] = 0.0
        mapping.force_srange = True
    with pytest.raises(ValueError, match="dmin"):
        mapping.run_s2g(with_reference=False)
    assert apumd_cfg.dscp["smax"] == 14.0


@pytest.mark.parametrize(("stat", "distance"), [(1.0, 1.0), (0.0, 0.5)])
def test_mapping_resolves_weight_or_skipped_stat(mapping, stat, distance) -> None:
    apumd_cfg.weight["train_attr.min_nbor_dist"] = stat
    mapping.run_s2g(with_reference=False)
    assert apumd_cfg.dscp["dmin"] == distance
    assert apumd_cfg.dscp["smax"] == pytest.approx(r2s(distance, 0.5, 6.0))


@pytest.mark.parametrize("force", [False, True])
def test_build_map_uses_resolved_distance_for_u2s(mapping, monkeypatch, force) -> None:
    apumd_cfg.weight["train_attr.min_nbor_dist"] = 0.0
    apumd_cfg.dscp["rc_max"] = 8.0
    if force:
        apumd_cfg.dscp["smin"] = 0.0
        mapping.force_srange = True

    def empty_embedding(samples):
        zeros = np.zeros((len(samples), apumd_cfg.dscp["M1"]))
        return {"g": [zeros], "g_grad": [zeros], "g_grad_grad": [zeros]}

    monkeypatch.setattr(mapping, "_run_s2g_batch", empty_embedding)
    tables = mapping.build_map()
    # At the first nonzero knot, r = sqrt(64/512) is below the 0.4 clamp.
    assert tables["s"][0][1, 3] == pytest.approx(1 / 0.4)
    assert tables["h"][0][1, 3] == pytest.approx(1 / 0.4**2)
    if force:
        saved = np.load(mapping.config_file, allow_pickle=True)[0]
        assert saved["dscp"]["dmin"] == 0.5


def test_resolved_dmin_exposes_table_overflow(mapping, monkeypatch) -> None:
    monkeypatch.delenv("APUMD_ALLOW_SRANGE_OVERFLOW", raising=False)
    apumd_cfg.weight["descrpt_attr.t_std"].fill(0.01)
    apumd_cfg.weight["train_attr.min_nbor_dist"] = 1.0
    with pytest.raises(ValueError, match="exceeds the s->G table"):
        mapping.run_s2g(with_reference=False)
    assert apumd_cfg.dscp["smax"] == pytest.approx(r2s(1.0, 0.5, 6.0) / 0.01)


def test_saved_range_needs_no_new_distance(mapping) -> None:
    apumd_cfg.dscp["smin"] = -1.0
    mapping.run_s2g(with_reference=False)
    assert apumd_cfg.dscp["smin"] == -1.0
    assert apumd_cfg.dscp["smax"] == 14.0
