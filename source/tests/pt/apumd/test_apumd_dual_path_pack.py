# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dual path packing: the same config + weight + map must give one model.pb.

Compare the PT and TensorFlow packers byte by byte. Both backends are required.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("tensorflow")

from deepmd.pt.apumd.entrypoints.mapt import (
    mapt as pt_mapt,
)
from deepmd.pt.apumd.entrypoints.wrap import (
    Wrap as PtWrap,
)
from deepmd.tf.apumd.entrypoints.wrap import (
    Wrap as TfWrap,
)
from deepmd.tf.apumd.utils.config import (
    apumd_cfg as tf_apumd_cfg,
)

REF_DIR = Path(__file__).parent / "ref"
CONFIG = REF_DIR / "config_v1_cnn.npy"
WEIGHT = REF_DIR / "weight_v1_cnn.npy"


def _load(path):
    return dict(np.load(path, allow_pickle=True)[0])


def _make_case(tmp_path, dmin, numb_fparam, smin=None):
    """Build config/weight/map for one variant, map built by the PT mapt."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = _load(CONFIG)
    cfg["dscp"] = dict(cfg["dscp"])
    cfg["fitn"] = dict(cfg["fitn"])
    cfg["ctrl"] = dict(cfg["ctrl"])
    cfg["size"] = dict(cfg["size"])
    # dmin is resolved (float) before mapt in both pipelines
    cfg["dscp"]["dmin"] = float(dmin)
    if smin is not None:
        # the switch range resolved by get_s_range() before mapt
        cfg["dscp"]["smin"] = float(smin)
    cfg["fitn"]["numb_fparam"] = int(numb_fparam)
    # TF save always writes PATCH_VERSION; older fixtures do not have it
    cfg["ctrl"].setdefault("PATCH_VERSION", 0)

    weight = _load(WEIGHT)
    net_size = int(cfg["fitn"]["neuron"][0])
    if numb_fparam:
        weight["fitting_attr.t_fparam_avg"] = np.zeros(numb_fparam)
        weight["fitting_attr.t_fparam_istd"] = np.ones(numb_fparam)
        weight["layer_0.fweight"] = np.linspace(
            -0.5, 0.5, numb_fparam * net_size
        ).reshape(numb_fparam, net_size)

    cfg_src = tmp_path / "config_src.npy"
    np.save(cfg_src, [cfg])
    weight_path = tmp_path / "weight.npy"
    np.save(weight_path, [weight])

    map_path = tmp_path / "map.npy"
    pt_mapt(
        apumd_config=str(cfg_src),
        apumd_weight=str(weight_path),
        apumd_map=str(map_path),
    )
    return cfg_src, weight_path, map_path


def _copy_cfg(src, dst):
    np.save(dst, [np.load(src, allow_pickle=True)[0]])
    return dst


@pytest.mark.parametrize(
    ("dmin", "numb_fparam"),
    [(0.0, 0), (0.9, 0), (0.0, 1), (0.9, 1)],
)
def test_tf_and_pt_wrap_are_byte_identical(tmp_path, dmin, numb_fparam):
    cfg_src, weight_path, map_path = _make_case(
        tmp_path, dmin=dmin, numb_fparam=numb_fparam
    )

    cfg_tf = _copy_cfg(cfg_src, tmp_path / "config_tf.npy")
    cfg_pt = _copy_cfg(cfg_src, tmp_path / "config_pt.npy")
    pb_tf = tmp_path / "model_tf.pb"
    pb_pt = tmp_path / "model_pt.pb"

    old_numb_fparam = tf_apumd_cfg.numb_fparam
    try:
        # TF reads numb_fparam from the running config, not from config.npy
        tf_apumd_cfg.numb_fparam = int(numb_fparam)
        TfWrap(str(cfg_tf), str(weight_path), str(map_path), str(pb_tf)).wrap()
    finally:
        tf_apumd_cfg.numb_fparam = old_numb_fparam
    PtWrap(str(cfg_pt), str(weight_path), str(map_path), str(pb_pt)).wrap()

    size_tf = _load(cfg_tf)["size"]
    size_pt = _load(cfg_pt)["size"]
    assert size_pt["NH_DATA"] == size_tf["NH_DATA"]
    assert size_pt["NW_DATA"] == size_tf["NW_DATA"]

    data_tf = pb_tf.read_bytes()
    data_pt = pb_pt.read_bytes()
    assert len(data_pt) == len(data_tf)
    # first difference reported for easier debugging of a layout drift
    if data_pt != data_tf:
        pos = next(
            i for i, (a, b) in enumerate(zip(data_pt, data_tf, strict=False)) if a != b
        )
        pytest.fail(f"model.pb differs at byte {pos} of {len(data_tf)}")


def test_smin_variants_change_the_packed_map(tmp_path):
    """A different resolved switch range must not collapse to the same package.

    ``dscp.dmin`` only reaches the device package indirectly, through
    ``get_s_range()`` -> ``dscp.smin``/``smax``; on the 1.1.x layout ``smin`` is
    what the mapping table and the packed config actually consume (verified: TF
    and PT both ignore a bare ``dmin`` change and both react to ``smin``).
    """
    smin = float(_load(CONFIG)["dscp"]["smin"])
    cfg_a, weight_a, map_a = _make_case(tmp_path / "a", dmin=0.0, numb_fparam=0)
    cfg_b, weight_b, map_b = _make_case(
        tmp_path / "b", dmin=0.0, numb_fparam=0, smin=smin - 1.0
    )
    pb_a = tmp_path / "a" / "model.pb"
    pb_b = tmp_path / "b" / "model.pb"
    PtWrap(str(cfg_a), str(weight_a), str(map_a), str(pb_a)).wrap()
    PtWrap(str(cfg_b), str(weight_b), str(map_b), str(pb_b)).wrap()
    assert map_a.read_bytes() != map_b.read_bytes()
    assert pb_a.read_bytes() != pb_b.read_bytes()
