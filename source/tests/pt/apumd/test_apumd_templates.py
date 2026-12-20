# SPDX-License-Identifier: LGPL-3.0-or-later
"""Template parity between the PT and the TF APUMD data modules.

The TF module is never imported: only the two literal template assignments of
``deepmd/tf/apumd/data/data.py`` are read with :mod:`ast`.  Together with the
torch-free APUMD import helper this test runs with numpy only.
"""

from __future__ import annotations

import ast
import copy
import importlib
import pathlib
import sys
import types

import pytest

_REPO_ROOT = next(
    path
    for path in pathlib.Path(__file__).resolve().parents
    if (path / "deepmd" / "tf" / "apumd" / "data" / "data.py").is_file()
)


def _import_apumd_module(module_name: str):
    """Import a ``deepmd.pt.apumd`` module without importing torch.

    ``deepmd.pt.__init__`` imports ``torch``; when torch is unavailable the
    intermediate packages are registered as plain package skeletons so that
    only the requested module graph (numpy only) is executed.
    """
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


def _tf_templates() -> dict:
    """Read the TF template dicts with ``ast`` (no TF import)."""
    path = _REPO_ROOT / "deepmd" / "tf" / "apumd" / "data" / "data.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {"jdata_config_tmp", "jdata_deepmd_input_tmp"}
    templates = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in wanted:
            templates[target.id] = ast.literal_eval(node.value)
    return templates


_TF = _tf_templates()
_DATA = _import_apumd_module("deepmd.pt.apumd.data.data")
_CONFIG = _import_apumd_module("deepmd.pt.apumd.utils.config")

# sub_version -> (max_nnei, fea_size, net_size, NSTDM, NSTDM_M1, NSTDM_M2)
_APPENDIX_A = {
    1: (128, 32, 128, 32, 32, 1),
    2: (256, 32, 128, 64, 32, 2),
    3: (128, 64, 256, 64, 64, 1),
    4: (256, 64, 256, 128, 64, 2),
    5: (128, 64, 128, 64, 64, 1),
}


def _diff_report(left, right, path=""):
    """Return human readable differences between two nested dicts."""
    diffs = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left:
                diffs.append(f"{path}/{key}: missing in PT")
            elif key not in right:
                diffs.append(f"{path}/{key}: missing in TF")
            else:
                diffs.extend(_diff_report(left[key], right[key], f"{path}/{key}"))
        return diffs
    if left != right or type(left) is not type(right):
        diffs.append(f"{path}: TF={left!r} != PT={right!r} ({type(right).__name__})")
    return diffs


def test_config_template_matches_tf_field_by_field():
    """``jdata_config`` must be a field-by-field copy of ``jdata_config_tmp``."""
    diffs = _diff_report(_TF["jdata_config_tmp"], _DATA.jdata_config)
    assert not diffs, "template differences vs TF:\n" + "\n".join(diffs)


def test_deepmd_input_template_matches_tf_field_by_field():
    """``jdata_deepmd_input`` must be a field-by-field copy of the TF one."""
    diffs = _diff_report(_TF["jdata_deepmd_input_tmp"], _DATA.jdata_deepmd_input)
    assert not diffs, "template differences vs TF:\n" + "\n".join(diffs)


def test_templates_are_exposed_with_the_tf_names():
    """The TF names must exist in the PT module as well."""
    assert _DATA.jdata_config_tmp == _DATA.jdata_config
    assert _DATA.jdata_deepmd_input_tmp == _DATA.jdata_deepmd_input


@pytest.mark.parametrize(
    "name",
    [
        "jdata_config_v1",
        "jdata_config_v1_ni128",
        "jdata_config_v1_ni256",
        "jdata_config_v0",
        "jdata_deepmd_input_v1",
        "jdata_deepmd_input_v1_ni128",
        "jdata_deepmd_input_v1_ni256",
        "jdata_deepmd_input_v0",
        "jdata_config_ni128",
        "jdata_config_ni256",
        "jdata_deepmd_input_ni128",
        "jdata_deepmd_input_ni256",
    ],
)
def test_legacy_pt_aliases_are_still_importable(name):
    """Old PT names stay part of the public surface of the module."""
    assert hasattr(_DATA, name)
    is_config = name.startswith("jdata_config")
    reference = copy.deepcopy(
        _DATA.jdata_config_tmp if is_config else _DATA.jdata_deepmd_input_tmp
    )
    if name.endswith("_ni256"):
        if is_config:
            reference["dscp"].update(sel=256, SEL=256, NI=256)
            cfg = _CONFIG.ApumdConfig({})
            preset, _ = cfg.set_jdata_by_version("1.1.2.0")
            reference["ctrl"] = preset["ctrl"]
            cfg.init_from_config(getattr(_DATA, name))
            assert (cfg.sub_version, cfg.max_nnei, cfg.dscp["sel"]) == (2, 256, 256)
        else:
            reference["apumd"]["max_nnei"] = 256
            reference["model"]["descriptor"]["sel"] = 256
    assert getattr(_DATA, name) == reference


@pytest.mark.parametrize(
    ("prefix", "field"), [("jdata_config", "dscp"), ("jdata_deepmd_input", "model")]
)
def test_neighbor_templates_are_independent(prefix, field):
    aliases = ["_tmp", "_ni128", "_ni256", "_v1_ni128", "_v1_ni256"]
    assert len({id(getattr(_DATA, prefix + name)[field]) for name in aliases}) == len(
        aliases
    )


def test_welcome_and_citation_are_kept():
    assert _DATA.APUMD_WELCOME
    assert _DATA.APUMD_CITATION[0] == "Please read and cite:"


def test_hardware_constants_follow_tf():
    """NBIT_NEIB=9, dscp.dmin=0 and rc_lim (not rc_min) are TF facts."""
    dscp = _DATA.jdata_config["dscp"]
    assert dscp["dmin"] == 0
    assert dscp["rc_lim"] == 0.5
    assert "rc_min" not in dscp
    assert _DATA.jdata_config["nbit"]["NBIT_NEIB"] == 9
    assert "PATCH_VERSION" in _DATA.jdata_config["ctrl"]
    assert "NSTDM_M1X" not in _DATA.jdata_config["ctrl"]
    assert _DATA.jdata_config["fitn"]["numb_fparam"] == 0
    assert _DATA.jdata_config["end"] == ""


@pytest.mark.parametrize("sub_version", sorted(_APPENDIX_A))
def test_init_config_by_version_derived_values(sub_version):
    """Derived values of the five presets must follow appendix A."""
    max_nnei, fea_size, net_size, nstdm, nstdm_m1, nstdm_m2 = _APPENDIX_A[sub_version]
    cfg = _CONFIG.ApumdConfig(
        {
            "version": 1,
            "max_nnei": max_nnei,
            "fea_size": fea_size,
            "net_size": net_size,
            "enable": False,
            "config_file": "none",
            "weight_file": "none",
            "map_file": "none",
            "seed": [1, 1],
            "numb_fparam": 0,
        }
    )
    assert (cfg.version, cfg.sub_version) == (1, sub_version)

    cfg.init_config_by_version(1, sub_version)

    assert cfg.ctrl["VERSION"] == 1
    assert cfg.ctrl["SUB_VERSION"] == sub_version
    assert cfg.ctrl["PATCH_VERSION"] == 0
    assert cfg.ctrl["MAX_NNEI"] == max_nnei
    assert cfg.ctrl["NSTDM"] == nstdm
    assert cfg.ctrl["NSTDM_M1"] == nstdm_m1
    assert cfg.ctrl["NSTDM_M2"] == nstdm_m2
    assert cfg.dscp["neuron"] == [fea_size] * 3
    assert cfg.dscp["sel"] == max_nnei
    assert cfg.dscp["NI"] == max_nnei
    assert cfg.fitn["neuron"] == [net_size] * 3

    # the generated deepmd input follows the same table
    descrpt = cfg.jdata_deepmd_input["model"]["descriptor"]
    fitn = cfg.jdata_deepmd_input["model"]["fitting_net"]
    apumd = cfg.jdata_deepmd_input["apumd"]
    assert descrpt["neuron"] == [fea_size] * 3
    assert fitn["neuron"] == [net_size] * 3
    assert apumd["version"] == 1
    assert apumd["max_nnei"] == max_nnei
    assert apumd["fea_size"] == fea_size
    assert apumd["net_size"] == net_size


@pytest.mark.parametrize("sub_version", sorted(_APPENDIX_A))
def test_sub_version_detection_from_model_size(sub_version):
    """``(max_nnei, fea_size, net_size)`` -> sub_version."""
    max_nnei, fea_size, net_size = _APPENDIX_A[sub_version][:3]
    cfg = _CONFIG.ApumdConfig(
        {
            "version": 1,
            "max_nnei": max_nnei,
            "fea_size": fea_size,
            "net_size": net_size,
            "enable": False,
        }
    )
    assert (cfg.version, cfg.sub_version) == (1, sub_version)


@pytest.mark.parametrize(
    "max_nnei, fea_size, net_size",
    [(256, 32, 256), (128, 32, 256), (256, 64, 128), (64, 64, 64)],
)
def test_unsupported_model_size_raises(max_nnei, fea_size, net_size):
    """Invalid combinations must raise instead of exiting (TF ``exit()``)."""
    with pytest.raises(ValueError):
        _CONFIG.ApumdConfig(
            {
                "version": 1,
                "max_nnei": max_nnei,
                "fea_size": fea_size,
                "net_size": net_size,
                "enable": False,
            }
        )


def test_unknown_version_raises():
    """Only ``1.1.1.0`` ... ``1.1.5.0`` are valid."""
    cfg = _CONFIG.ApumdConfig({"version": 1, "enable": False})
    with pytest.raises(ValueError):
        cfg.set_jdata_by_version("1.1.6.0")
    with pytest.raises(ValueError):
        cfg.set_jdata_by_version("1.0.0.0")
