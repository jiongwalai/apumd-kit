# SPDX-License-Identifier: LGPL-3.0-or-later
from importlib import import_module

import pytest

from deepmd.pt.apumd import entrypoints, utils
from deepmd.pt.apumd.entrypoints.mapt import MapTable
from deepmd.pt.apumd.entrypoints.wrap import Wrap
from deepmd.pt.apumd.utils.config import apumd_cfg
from deepmd.pt.apumd.utils.fio import FioDic, FioTxt


@pytest.mark.parametrize("package", [entrypoints, utils])
def test_declared_names_are_available(package):
    for name in package.__all__:
        assert getattr(package, name) is not None
    with pytest.raises(AttributeError):
        getattr(package, "missing_export")


def test_entrypoint_modules_retain_their_identity():
    assert entrypoints.mapt is import_module("deepmd.pt.apumd.entrypoints.mapt")
    assert entrypoints.wrap is import_module("deepmd.pt.apumd.entrypoints.wrap")
    assert entrypoints.Wrap is Wrap
    assert entrypoints.MapTable is MapTable


@pytest.mark.parametrize("suffix", [".json", ".npy", ".txt"])
def test_missing_file_defaults_are_fresh(tmp_path, suffix):
    reader = FioTxt() if suffix == ".txt" else FioDic()
    path = str(tmp_path / ("absent" + suffix))
    value = reader.load(path)
    assert not value
    assert reader.load(path) is not value
    assert reader.load(path, None) is None


@pytest.mark.parametrize(
    "method",
    [
        "build_map",
        "run_u2s",
        "build_u2s_grad",
        "build_s2g",
        "build_s2g_grad",
        "wrap_map",
    ],
)
def test_reject_unknown_mapping_version(monkeypatch, method):
    monkeypatch.setattr(apumd_cfg, "version", 9)
    cls = Wrap if method == "wrap_map" else MapTable
    instance = cls.__new__(cls)
    instance.Gs_Gt_mode = 2
    with pytest.raises(ValueError, match="VERSION=1"):
        getattr(instance, method)(*([None] if method == "build_s2g" else []))
