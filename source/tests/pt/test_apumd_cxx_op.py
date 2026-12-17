# SPDX-License-Identifier: LGPL-3.0-or-later
import platform
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from deepmd import env
from deepmd.pt import cxx_op


@pytest.fixture
def op_loader(tmp_path, monkeypatch):
    """Load the module in isolation without registering real Torch operators."""
    ops = SimpleNamespace(
        loaded_libraries=set(),
        load_library=Mock(),
        deepmd=SimpleNamespace(),
        deepmd_apumd=SimpleNamespace(),
    )
    monkeypatch.setattr(torch, "ops", ops)
    monkeypatch.setattr(env, "SHARED_LIB_DIR", tmp_path)
    monkeypatch.setattr(env, "GLOBAL_CONFIG", {})
    filename = (
        "deepmd_op_pt.dll" if platform.system() == "Windows" else "libdeepmd_op_pt.so"
    )
    return ops, tmp_path / filename


def _complete_namespace():
    return SimpleNamespace(**{name: Mock() for name in cxx_op._APUMD_REQUIRED_OPS})


def test_partial_apumd_library_uses_torch(op_loader):
    ops, core = op_loader
    (core.parent / "libdeepmd_apumd_pt.so").touch()
    ops.deepmd_apumd.flt = Mock()
    flags = runpy.run_path(cxx_op.__file__)
    assert not flags["ENABLE_APUMD_CXX_OP"]


@pytest.mark.parametrize("missing", cxx_op._APUMD_REQUIRED_OPS)
def test_incomplete_core_keeps_custom_ops_enabled(op_loader, missing):
    ops, core = op_loader
    core.touch()
    ops.deepmd_apumd = _complete_namespace()
    delattr(ops.deepmd_apumd, missing)
    flags = runpy.run_path(cxx_op.__file__)
    assert flags["ENABLE_CUSTOMIZED_OP"]
    assert not flags["ENABLE_APUMD_CXX_OP"]


def test_load_core_once_without_optional_library(op_loader):
    ops, core = op_loader
    core.touch()
    flags = runpy.run_path(cxx_op.__file__)
    ops.load_library.assert_called_once_with(core.resolve())
    assert flags["ENABLE_CUSTOMIZED_OP"]
    assert not flags["ENABLE_APUMD_CXX_OP"]


def test_core_abi_failure_propagates(op_loader):
    ops, core = op_loader
    core.touch()
    env.GLOBAL_CONFIG.update(
        pt_version=torch.__version__,
        pt_cxx11_abi_flag=str(int(not torch.compiled_with_cxx11_abi())),
    )
    ops.load_library.side_effect = OSError("incompatible library")
    with pytest.raises(RuntimeError, match="CXX11_ABI_FLAG"):
        runpy.run_path(cxx_op.__file__)


@pytest.mark.parametrize("error", [OSError, RuntimeError])
def test_optional_load_failure_warns_and_falls_back(op_loader, caplog, error):
    ops, core = op_loader
    (core.parent / "libdeepmd_apumd_pt.so").touch()
    ops.load_library.side_effect = error("missing dependency")
    flags = runpy.run_path(cxx_op.__file__)
    assert not flags["ENABLE_APUMD_CXX_OP"]
    assert "libdeepmd_apumd_pt.so: missing dependency" in caplog.text


def test_preloaded_core_with_apumd_kernels(op_loader):
    ops, core = op_loader
    core.touch()
    ops.deepmd.enable_mpi = Mock()
    ops.deepmd_apumd = _complete_namespace()
    flags = runpy.run_path(cxx_op.__file__)
    ops.load_library.assert_not_called()
    assert flags["ENABLE_CUSTOMIZED_OP"]
    assert flags["ENABLE_APUMD_CXX_OP"]
