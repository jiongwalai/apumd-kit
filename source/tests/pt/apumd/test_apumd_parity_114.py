# SPDX-License-Identifier: LGPL-3.0-or-later
"""PT/TF parity on APUMD ``1.1.4.0``.

``ref/config_114_cnn.npy`` and ``ref/weight_114_cnn.npy`` were produced by the
frozen TF pipeline (``dp --tf train-apumd``) on ``examples/nvnmd/data``, so they
are a *fixed-weight* export fixture: ``map.npy`` and ``model.pb`` are rebuilt by
both backends from them and must be identical.  That keeps the committed binary
payload at one weight file instead of also storing the 2 MB map and 2.5 MB
device package.

Requires both TensorFlow and PyTorch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("tensorflow")

from deepmd.pt.apumd.data.data import (
    jdata_deepmd_input_tmp,
)
from deepmd.pt.apumd.entrypoints.mapt import (
    MapTable as PtMapTable,
)
from deepmd.pt.apumd.entrypoints.wrap import (
    Wrap as PtWrap,
)
from deepmd.pt.apumd.utils.config import (
    ApumdConfig,
)
from deepmd.tf.apumd.entrypoints.mapt import (
    MapTable as TfMapTable,
)
from deepmd.tf.apumd.entrypoints.wrap import (
    Wrap as TfWrap,
)
from deepmd.tf.apumd.data.data import (
    jdata_deepmd_input_tmp as tf_jdata_deepmd_input_tmp,
)
from deepmd.tf.apumd.utils.config import (
    apumd_cfg as tf_apumd_cfg,
)

REF_DIR = Path(__file__).resolve().parent / "ref"
CONFIG = REF_DIR / "config_114_cnn.npy"
WEIGHT = REF_DIR / "weight_114_cnn.npy"


def _load(path) -> dict:
    return dict(np.load(path, allow_pickle=True)[0])


def _make_case(tmp_path, numb_fparam: int):
    """Config/weight pair for one ``numb_fparam`` variant."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = _load(CONFIG)
    cfg["fitn"] = dict(cfg["fitn"])
    cfg["fitn"]["numb_fparam"] = int(numb_fparam)
    weight = _load(WEIGHT)
    if numb_fparam:
        net_size = int(cfg["fitn"]["neuron"][0])
        weight["fitting_attr.t_fparam_avg"] = np.linspace(-0.3, 0.3, numb_fparam)
        weight["fitting_attr.t_fparam_istd"] = np.full(numb_fparam, 1.5)
        weight["layer_0.fweight"] = np.linspace(
            -0.5, 0.5, numb_fparam * net_size
        ).reshape(numb_fparam, net_size)
    cfg_path = tmp_path / "config.npy"
    weight_path = tmp_path / "weight.npy"
    np.save(cfg_path, [cfg])
    np.save(weight_path, [weight])
    return cfg_path, weight_path


def test_fixture_is_the_locked_first_round_preset():
    ctrl = _load(CONFIG)["ctrl"]
    assert int(ctrl["VERSION"]) == 1
    assert int(ctrl["SUB_VERSION"]) == 4
    assert int(ctrl["MAX_NNEI"]) == 256
    assert int(ctrl["NSTDM"]) == 128
    assert int(ctrl["NSTDM_M1"]) == 64
    assert int(ctrl["NSTDM_M2"]) == 2
    assert [_load(CONFIG)["fitn"]["neuron"][0]] == [256]


def test_pt_version_table_derives_the_same_ctrl_block():
    """``1.1.4.0`` must map to the same device layout in both backends."""
    cfg = ApumdConfig(dict(jdata_deepmd_input_tmp["apumd"]))
    derived, _ = cfg.set_jdata_by_version("1.1.4.0")
    ctrl = derived["ctrl"]
    reference = _load(CONFIG)["ctrl"]
    for key in ("VERSION", "SUB_VERSION", "MAX_NNEI", "NSTDM", "NSTDM_M1", "NSTDM_M2"):
        assert int(ctrl[key]) == int(reference[key]), key
    assert list(derived["fitn"]["neuron"]) == list(_load(CONFIG)["fitn"]["neuron"])


def test_map_tables_are_tf_identical(tmp_path):
    # TF's MapTable reads the template itself (``jdata_deepmd_input_tmp["apumd"]``,
    # no copy) and takes max_nnei/fea_size/net_size from it, so it only builds a
    # non-default preset when its own pipeline has written those into the
    # template.  Prime it the same way, then restore.  PT's MapTable reads the
    # version out of ``config.npy`` and needs none of this.
    apumd_defaults = tf_jdata_deepmd_input_tmp["apumd"]
    saved = {k: apumd_defaults[k] for k in ("max_nnei", "fea_size", "net_size")}
    try:
        apumd_defaults.update({"max_nnei": 256, "fea_size": 64, "net_size": 256})
        tf_apumd_cfg.init_config_by_version(1, 4)
        cfg, weight = _make_case(tmp_path, numb_fparam=0)
        pt_map = PtMapTable(
            str(cfg), str(weight), str(tmp_path / "map_pt.npy")
        ).build_map()
        tf_map = TfMapTable(
            str(cfg), str(weight), str(tmp_path / "map_tf.npy")
        ).build_map()
    finally:
        apumd_defaults.update(saved)

    assert sorted(pt_map) == sorted(tf_map)
    for key in ("s", "h", "g", "k", "gt", "t_ebd", "davg_opp", "dstd_inv"):
        np.testing.assert_allclose(pt_map[key], tf_map[key], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("numb_fparam", [0, 1])
def test_device_package_is_byte_identical_to_tf(tmp_path, numb_fparam, monkeypatch):
    cfg, weight = _make_case(tmp_path, numb_fparam=numb_fparam)
    pt_map = tmp_path / "map.npy"
    PtMapTable(str(cfg), str(weight), str(pt_map)).build_map()

    pb_tf = tmp_path / "model_tf.pb"
    pb_pt = tmp_path / "model_pt.pb"
    # Both packers rewrite their config. Give each the original input.
    cfg_tf = tmp_path / "config_tf.npy"
    cfg_pt = tmp_path / "config_pt.npy"
    cfg_tf.write_bytes(cfg.read_bytes())
    cfg_pt.write_bytes(cfg.read_bytes())
    monkeypatch.setattr(tf_apumd_cfg, "numb_fparam", numb_fparam)
    TfWrap(str(cfg_tf), str(weight), str(pt_map), str(pb_tf)).wrap()
    PtWrap(str(cfg_pt), str(weight), str(pt_map), str(pb_pt)).wrap()
    assert _load(cfg_tf)["fitn"]["numb_fparam"] == numb_fparam
    assert _load(cfg_pt)["fitn"]["numb_fparam"] == numb_fparam

    data_tf = pb_tf.read_bytes()
    assert len(pb_pt.read_bytes()) == len(data_tf)
    if pb_pt.read_bytes() != data_tf:
        pos = next(
            i
            for i, (a, b) in enumerate(zip(pb_pt.read_bytes(), data_tf, strict=True))
            if a != b
        )
        pytest.fail(f"model.pb differs at byte {pos} of {len(data_tf)}")


def test_both_packers_reject_distinct_frame_statistics(tmp_path, monkeypatch):
    cfg, weight = _make_case(tmp_path, numb_fparam=2)
    pt_map = tmp_path / "map.npy"
    PtMapTable(str(cfg), str(weight), str(pt_map)).build_map()
    # Reproduce a standalone TF process whose globals still hold the defaults.
    monkeypatch.setattr(tf_apumd_cfg, "numb_fparam", 0)
    for backend, packer in (("tf", TfWrap), ("pt", PtWrap)):
        cfg_copy = tmp_path / f"config_{backend}.npy"
        cfg_copy.write_bytes(cfg.read_bytes())
        output = tmp_path / f"model_{backend}.pb"
        wrapper = packer(str(cfg_copy), str(weight), str(pt_map), str(output))
        with pytest.raises(ValueError, match="shared frame parameter statistics"):
            wrapper.wrap_fparam()
