# SPDX-License-Identifier: LGPL-3.0-or-later
"""``ApumdConfig`` parity with the TF implementation.

Covers the saved ``config.npy`` layout, the derived scalars, the rejected
settings, ``apply_min_nbor_dist`` (TF ``check_switch_range`` priority) and
``get_s_range``.  Use the checked-in TensorFlow 1.1.4.0 export for the
version-derived configuration checks.
"""

from __future__ import annotations

import importlib
import pathlib
import sys
import types
from copy import (
    deepcopy,
)

import numpy as np
import pytest

_REPO_ROOT = next(
    path
    for path in pathlib.Path(__file__).resolve().parents
    if (path / "deepmd" / "tf" / "apumd" / "data" / "data.py").is_file()
)
_REF_DIR = pathlib.Path(__file__).resolve().parent / "ref"

_SAVE_KEYS = {"dscp", "fitn", "dpin", "size", "ctrl", "nbit", "end"}


def _import_apumd_module(module_name: str):
    """Import a ``deepmd.pt.apumd`` module without importing torch."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        parts = module_name.split(".")
        for idx in range(1, len(parts)):
            pkg = ".".join(parts[:idx])
            if pkg in sys.modules:
                continue
            stub = types.ModuleType(pkg)
            stub.__path__ = [str(_REPO_ROOT.joinpath(*pkg.split(".")))]
            stub.__package__ = pkg
            sys.modules[pkg] = stub
        return importlib.import_module(module_name)


_CONFIG = _import_apumd_module("deepmd.pt.apumd.utils.config")
_DATA = _import_apumd_module("deepmd.pt.apumd.data.data")
_FIO = _import_apumd_module("deepmd.pt.apumd.utils.fio")
_OP = _import_apumd_module("deepmd.pt.apumd.utils.op")


def _make_cfg(**overrides):
    """A fully initialized 1.1.4.0 (256/64/256) configuration."""
    jdata = {
        "version": 1,
        "max_nnei": 256,
        "fea_size": 64,
        "net_size": 256,
        "enable": True,
        "config_file": "none",
        "weight_file": "none",
        "map_file": "none",
        "seed": [1, 1],
        "numb_fparam": 0,
        "restore_descriptor": False,
        "restore_fitting_net": False,
        "quantize_descriptor": False,
        "quantize_fitting_net": False,
    }
    jdata.update(overrides)
    return _CONFIG.ApumdConfig(jdata)


def _walk_leaves(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _walk_leaves(value, f"{path}/{key}")
    elif isinstance(node, list | tuple):
        for idx, value in enumerate(node):
            yield from _walk_leaves(value, f"{path}[{idx}]")
    else:
        yield path, node


def test_config_rejects_more_than_31_types():
    cfg = _make_cfg()
    with pytest.raises(ValueError, match="at most 31 element types; got 32"):
        cfg.init_from_deepmd_input({"type_map": [f"E{idx}" for idx in range(32)]})

    loaded = deepcopy(cfg.config)
    loaded["dpin"]["type_map"] = [f"E{idx}" for idx in range(32)]
    with pytest.raises(ValueError, match="at most 31 element types; got 32"):
        cfg.init_from_config(loaded)


@pytest.mark.parametrize("sub_version", [1, 2, 3, 4, 5])
def test_saved_config_has_the_tf_key_set(tmp_path, sub_version):
    """``save()`` writes exactly ``{dscp,fitn,dpin,size,ctrl,nbit,end}``."""
    combos = {
        1: (128, 32, 128),
        2: (256, 32, 128),
        3: (128, 64, 256),
        4: (256, 64, 256),
        5: (128, 64, 128),
    }
    max_nnei, fea_size, net_size = combos[sub_version]
    cfg = _make_cfg(max_nnei=max_nnei, fea_size=fea_size, net_size=net_size)
    assert cfg.sub_version == sub_version

    out = tmp_path / "config.npy"
    cfg.save(str(out))

    saved = np.load(str(out), allow_pickle=True)[0]
    assert set(saved) == _SAVE_KEYS
    for section in ("dscp", "fitn", "dpin", "size", "ctrl", "nbit"):
        assert set(saved[section]) == set(_DATA.jdata_config[section]), (
            f"{section} keys differ from the TF template"
        )


def test_saved_config_has_no_numpy_scalars(tmp_path):
    """All saved leaves are plain python objects (TF writes python types)."""
    cfg = _make_cfg()
    cfg.dscp["ntype"] = 2
    cfg.apply_min_nbor_dist({"train_attr.min_nbor_dist": 0.8})
    cfg.get_s_range(np.ones((2, 8)), np.ones((2, 8)))
    out = tmp_path / "config.npy"
    cfg.save(str(out))
    saved = np.load(str(out), allow_pickle=True)[0]
    for path, leaf in _walk_leaves(saved):
        assert not isinstance(leaf, np.generic), f"{path} is a numpy scalar"
        assert isinstance(leaf, int | float | str | bool | type(None)), path


def test_saved_scalar_values_follow_the_version_table(tmp_path):
    """Spot-check the scalars that end up in ``config.npy``."""
    cfg = _make_cfg()
    cfg.size["NH_DATA"] = [1, 2, 3, 4, 5, 6, 7]
    out = tmp_path / "config.npy"
    cfg.save(str(out))
    saved = np.load(str(out), allow_pickle=True)[0]

    ctrl = saved["ctrl"]
    assert ctrl["VERSION"] == 1
    assert ctrl["SUB_VERSION"] == 4
    assert ctrl["PATCH_VERSION"] == 0
    assert ctrl["MAX_NNEI"] == 256
    assert ctrl["NSTDM"] == 128
    assert ctrl["NSTDM_M1"] == 64
    assert ctrl["NSTDM_M2"] == 2
    assert ctrl["NSEL"] == 128
    assert ctrl["NSADV"] == 129
    assert saved["dscp"]["sel"] == 256
    assert saved["dscp"]["neuron"] == [64, 64, 64]
    assert saved["dscp"]["same_net"] == 1
    assert saved["nbit"]["NBIT_NEIB"] == 9
    assert saved["nbit"]["NBIT_SEL"] == 7
    assert saved["fitn"]["neuron"] == [256, 256, 256]
    assert saved["fitn"]["NLAYER"] == 4
    assert saved["size"]["NH_DATA"] == [1, 2, 3, 4, 5, 6, 7]
    assert saved["end"] == ""


def test_save_then_load_roundtrip(tmp_path):
    cfg = _make_cfg()
    out = tmp_path / "config.npy"
    cfg.save(str(out))
    assert cfg.save_path == str(out)
    loaded = _FIO.FioDic().load(str(out), {})
    assert loaded["ctrl"] == cfg.config["ctrl"]
    assert loaded["dscp"] == cfg.config["dscp"]


def test_invalid_apumd_version_raises():
    cfg = _make_cfg()
    with pytest.raises(ValueError):
        cfg.set_jdata_by_version("1.1.0.0")


def test_sel_greater_than_max_nnei_raises():
    """TF exits here; PT raises ``ValueError``."""
    cfg = _make_cfg(max_nnei=128, fea_size=32, net_size=128)  # 1.1.1.0 -> max_nnei 128
    with pytest.raises(ValueError):
        cfg.init_from_deepmd_input(
            {
                "descriptor": {
                    "sel": 256,
                    "rcut": 6.0,
                    "rcut_smth": 0.5,
                    "neuron": [32, 32, 32],
                    "axis_neuron": 4,
                    "type_one_side": True,
                }
            }
        )


def test_apply_min_nbor_dist_prefers_graph_value():
    cfg = _make_cfg()
    cfg.dscp["dmin"] = 0
    applied = cfg.apply_min_nbor_dist(
        {"train_attr.min_nbor_dist": 0.8}, graph_value=0.7
    )
    assert applied == pytest.approx(0.7)
    assert cfg.dscp["dmin"] == pytest.approx(0.7)


def test_apply_min_nbor_dist_uses_weight_value():
    cfg = _make_cfg()
    cfg.dscp["dmin"] = 0
    applied = cfg.apply_min_nbor_dist({"train_attr.min_nbor_dist": 0.8})
    assert applied == pytest.approx(0.8)
    assert cfg.dscp["dmin"] == pytest.approx(0.8)


@pytest.mark.parametrize("weight_value", [0.0, 1e-9, 1e-6 - 1e-12])
def test_apply_min_nbor_dist_falls_back_to_rcut_smth(weight_value):
    """A weight value below 1e-6 falls back to ``dscp['rcut_smth']``."""
    cfg = _make_cfg()
    cfg.dscp["dmin"] = 0
    applied = cfg.apply_min_nbor_dist({"train_attr.min_nbor_dist": weight_value})
    assert applied == pytest.approx(cfg.dscp["rcut_smth"])
    assert cfg.dscp["dmin"] == pytest.approx(cfg.dscp["rcut_smth"])


def test_apply_min_nbor_dist_keeps_dmin_when_nothing_is_available():
    cfg = _make_cfg()
    cfg.dscp["dmin"] = 0.123
    weight = {"descrpt_attr.t_avg": np.zeros((2, 8))}
    assert cfg.apply_min_nbor_dist(weight) is None
    assert cfg.dscp["dmin"] == pytest.approx(0.123)
    assert cfg.apply_min_nbor_dist(None) is None
    assert cfg.dscp["dmin"] == pytest.approx(0.123)


def test_apply_min_nbor_dist_accepts_numpy_and_none_graph_value():
    cfg = _make_cfg()
    applied = cfg.apply_min_nbor_dist(
        {"train_attr.min_nbor_dist": 0.8},
        graph_value=np.array([0.42], dtype=np.float32),
    )
    assert applied == pytest.approx(0.42, abs=1e-6)
    assert cfg.dscp["dmin"] == pytest.approx(0.42, abs=1e-6)


def test_get_s_range_derives_smin_smax_from_dmin():
    cfg = _make_cfg()
    cfg.dscp["ntype"] = 2
    cfg.dscp["rcut_smth"] = 0.5
    cfg.dscp["rcut"] = 6.0
    davg = np.array([[1.0, 0.0], [2.0, 0.0]])
    dstd = np.array([[0.5, 1.0], [1.0, 1.0]])

    # dmin below rcut_smth: s0 = 1 / dmin = 2.5
    cfg.dscp["dmin"] = 0.4
    assert cfg.get_s_range(davg, dstd) is None
    assert cfg.dscp["smin"] == pytest.approx(-2.0)
    assert cfg.dscp["smax"] == pytest.approx((2.5 - 1.0) / 0.5)

    # dmin == rcut_smth: s0 = 1 / rcut_smth = 2.0
    cfg.dscp["dmin"] = 0.5
    cfg.get_s_range(davg, dstd)
    assert cfg.dscp["smax"] == pytest.approx((2.0 - 1.0) / 0.5)

    # A template without a weight statistic cannot define a mapping range.
    cfg.dscp["dmin"] = 0
    with pytest.raises(ValueError, match="dmin"):
        cfg.get_s_range(davg, dstd)
    # Failed derivation must not replace the previous range with s0 = 0.
    assert cfg.dscp["smin"] == pytest.approx(-2.0)
    assert cfg.dscp["smax"] == pytest.approx((2.0 - 1.0) / 0.5)


def test_get_s_range_matches_r2s_of_the_switch_function():
    """``smax`` must be derived from ``r2s(dmin)``, not from ``dmin`` directly."""
    cfg = _make_cfg()
    cfg.dscp["ntype"] = 1
    dmin = 0.3
    cfg.dscp["dmin"] = dmin
    davg = np.array([[0.5, 0.0]])
    dstd = np.array([[2.0, 1.0]])
    cfg.get_s_range(davg, dstd)
    s0 = _OP.r2s(dmin, cfg.dscp["rcut_smth"], cfg.dscp["rcut"])
    assert cfg.dscp["smax"] == pytest.approx((s0 - 0.5) / 2.0)
    assert cfg.dscp["smin"] == pytest.approx(-0.5 / 2.0)


def test_get_s_range_ignores_missing_statistics():
    cfg = _make_cfg()
    cfg.dscp["ntype"] = 2
    cfg.dscp["smin"] = -2.0
    cfg.dscp["smax"] = 14.0
    assert cfg.get_s_range(None, None) is None
    assert cfg.dscp["smin"] == -2.0
    assert cfg.dscp["smax"] == 14.0


def test_set_ntype_updates_dscp_without_saving(tmp_path):
    cfg = _make_cfg()
    cfg.set_ntype(3)
    assert cfg.dscp["ntype"] == 3
    assert cfg.config["dscp"]["ntype"] == 3


def test_get_apumd_jdata_contains_the_required_fields():
    cfg = _make_cfg(numb_fparam=2)
    jdata = cfg.get_apumd_jdata()
    for key in (
        "version",
        "max_nnei",
        "fea_size",
        "net_size",
        "seed",
        "numb_fparam",
        "config_file",
        "weight_file",
        "map_file",
        "enable",
        "restore_descriptor",
        "restore_fitting_net",
        "quantize_descriptor",
        "quantize_fitting_net",
    ):
        assert key in jdata, f"missing {key}"
    assert jdata["fea_size"] == 64
    assert jdata["numb_fparam"] == 2
    assert jdata["seed"] == [1, 1]
    # ``device`` is a PT-only attribute, never part of the apumd input block
    assert "device" not in jdata
    assert cfg.device == "vu13p"


def test_get_model_jdata_carries_descriptor_and_fitting_net():
    cfg = _make_cfg()
    model = cfg.get_model_jdata()
    assert model["descriptor"]["sel"] == cfg.max_nnei
    assert model["descriptor"]["neuron"] == cfg.dscp["neuron"]
    assert model["fitting_net"]["neuron"] == cfg.fitn["neuron"]
    assert model["fitting_net"]["numb_fparam"] == cfg.fitn["numb_fparam"]


def test_init_from_jdata_empty_is_a_noop():
    cfg = _make_cfg()
    before = cfg.config["ctrl"].copy()
    assert cfg.init_from_jdata({}) is None
    assert cfg.config["ctrl"] == before


def _flatten(node, path=""):
    """Flatten a nested dict into ``{"/a/b": leaf}``."""
    leaves = {}
    if isinstance(node, dict):
        for key, value in node.items():
            leaves.update(_flatten(value, f"{path}/{key}"))
    else:
        leaves[path] = node
    return leaves


def test_version_derived_config_matches_tf_golden_1_1_4_0():
    """Compare the uninitialized template with a packed GeTe model.

    Training supplies the type map and neighbor statistics. Packing
    populates the row lengths and widths. Check the states on each side
    explicitly and compare every remaining version field recursively.
    """
    golden = np.load(_REF_DIR / "config_114_cnn.npy", allow_pickle=True)[0]
    pt = _flatten(_make_cfg().config)
    tf = _flatten(golden)
    pt_types = pt.pop("/dpin/type_map")
    tf_types = tf.pop("/dpin/type_map")
    assert pt_types == []
    assert tf_types == ["Ge", "Te"]
    for key, sizes in (
        ("NH_DATA", [128, 49664, 49664, 6144, 6144, 128, 131072, 131072, 65536, 8192]),
        ("NW_DATA", [18, 18, 18, 8, 8, 8, 8, 8, 8, 8]),
    ):
        pt_sizes = pt.pop(f"/size/{key}")
        tf_sizes = tf.pop(f"/size/{key}")
        assert pt_sizes == [0] * 7
        assert tf_sizes == sizes
    stat_keys = {"/dscp/dmin", "/dscp/smin", "/dscp/smax", "/dscp/ntype"}
    diffs = []
    for path in sorted(set(pt) | set(tf)):
        if path in stat_keys:
            continue
        tf_value = tf.get(path, "<missing>")
        pt_value = pt.get(path, "<missing>")
        if tf_value != pt_value:
            diffs.append(f"{path}: TF={tf_value!r} != PT={pt_value!r}")
    assert not diffs, "\n".join(diffs)
