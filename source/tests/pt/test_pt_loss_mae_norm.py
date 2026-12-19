# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for ``loss_func`` / ``f_use_norm`` of the PyTorch energy loss.

The schema checks are AST based and run without PyTorch. The numerical checks
compare the loss against hand-derived analytic values and require PyTorch.
"""

import ast
from pathlib import (
    Path,
)

import numpy as np
import pytest

CUR_DIR = Path(__file__).parent
ENER_PATH = CUR_DIR.parents[2] / "deepmd" / "pt" / "loss" / "ener.py"
ARGCHECK_PATH = CUR_DIR.parents[2] / "deepmd" / "utils" / "argcheck.py"


def _load_tree(path: Path) -> ast.Module:
    with open(path, encoding="utf-8") as fp:
        return ast.parse(fp.read())


def _find_function(path: Path, name: str) -> ast.FunctionDef:
    for node in ast.walk(_load_tree(path)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name} not found in {path}")


def _find_init(path: Path, class_name: str) -> ast.FunctionDef:
    for node in ast.walk(_load_tree(path)):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == "__init__":
                    return sub
    raise AssertionError(f"class {class_name} has no __init__ in {path}")


def _defaults(func: ast.FunctionDef) -> dict[str, object]:
    args = func.args
    result = {}
    positional = args.args[-len(args.defaults) :] if args.defaults else []
    for name, default in zip(positional, args.defaults, strict=False):
        result[name.arg] = ast.literal_eval(default)
    for name, default in zip(args.kwonlyargs, args.kw_defaults, strict=False):
        if default is not None:
            result[name.arg] = ast.literal_eval(default)
    return result


class TestLossSchema:
    """Signature/schema checks; these do not need PyTorch."""

    def test_ctor_has_new_options_with_compatible_defaults(self) -> None:
        defaults = _defaults(_find_init(ENER_PATH, "EnergyStdLoss"))
        assert defaults["loss_func"] == "mse"
        assert defaults["f_use_norm"] is False

    def test_argcheck_registers_new_options(self) -> None:
        loss_ener = _find_function(ARGCHECK_PATH, "loss_ener")
        found = {}
        for node in ast.walk(loss_ener):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id != "Argument" or not node.args:
                    continue
                name = ast.literal_eval(node.args[0])
                kwargs = {kw.arg: kw.value for kw in node.keywords}
                found[name] = kwargs
        for key, expected in (("loss_func", "mse"), ("f_use_norm", False)):
            assert key in found, f"{key} is not registered in loss_ener"
            assert ast.literal_eval(found[key]["default"]) == expected
            assert found[key]["optional"].value is True
        assert ast.literal_eval(found["f_use_norm"]["default"]) is False


def _torch():
    torch = pytest.importorskip("torch", reason="needs PyTorch")
    # ``source/tests/pt/__init__.py`` pins the default device to a cuda index
    # that does not exist, so a test must never rely on it.
    torch.set_default_device("cpu")
    return torch


def _np(tensor):
    """Host copy of a tensor: the loss accumulator lives on ``env.DEVICE``."""
    return tensor.detach().cpu().numpy()


class TestEnerStdLossMaeNorm:
    """Analytic checks of the mae / f_use_norm branches."""

    natoms = 3
    pref_e = 0.5
    pref_f = 2.0
    pref_v = 0.25

    def _loss(self, **kwargs):
        _torch()  # skip on machines without PyTorch
        from deepmd.pt.loss import (
            EnergyStdLoss,
        )

        # start == limit so that the pre-factors do not depend on the lr
        return EnergyStdLoss(
            starter_learning_rate=1.0,
            start_pref_e=self.pref_e,
            limit_pref_e=self.pref_e,
            start_pref_f=self.pref_f,
            limit_pref_f=self.pref_f,
            start_pref_v=self.pref_v,
            limit_pref_v=self.pref_v,
            **kwargs,
        )

    @staticmethod
    def _inputs():
        torch = _torch()

        def t(values):
            return torch.tensor(values, dtype=torch.float64)

        pred = {
            "energy": t([[4.0]]),
            "force": t([[1.0, 2.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]),
            "virial": t([[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0]]),
        }
        label = {
            "energy": t([[1.0]]),
            "find_energy": 1.0,
            "force": t([[0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 1.0, -2.0, 2.0]]),
            "find_force": 1.0,
            "virial": t([[1.0, -2.0, 0.5, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0]]),
            "find_virial": 1.0,
        }
        return pred, label

    def _call(self, loss, pred, label, natoms=None):
        def fake_model(**kwargs):
            return pred

        return loss(
            {},
            fake_model,
            label,
            self.natoms if natoms is None else natoms,
            1.0,
        )

    def _residuals(self):
        pred, label = self._inputs()
        de = (label["energy"] - pred["energy"]).numpy()
        df = (label["force"] - pred["force"]).numpy().reshape(-1, 3)
        dv = (label["virial"] - pred["virial"].reshape(-1, 9)).numpy()
        return de, df, dv

    def _mse_expected(self, de, df, dv) -> float:
        inv_n = 1.0 / self.natoms
        return (
            self.pref_e * inv_n * np.mean(np.square(de))
            + self.pref_f * np.mean(np.square(df))
            + self.pref_v * inv_n * np.mean(np.square(dv))
        )

    def test_mse_is_default_and_matches_reference(self) -> None:
        pred, label = self._inputs()
        _, default_loss, _ = self._call(self._loss(), pred, label)
        _, explicit_loss, _ = self._call(self._loss(loss_func="mse"), pred, label)
        de, df, dv = self._residuals()
        expected = self._mse_expected(de, df, dv)
        assert np.allclose(_np(default_loss), expected, atol=1e-12)
        assert np.allclose(_np(explicit_loss), expected, atol=1e-12)

    def test_mae_energy_and_virial(self) -> None:
        pred, label = self._inputs()
        _, loss, more = self._call(self._loss(loss_func="mae"), pred, label)
        de, df, dv = self._residuals()
        inv_n = 1.0 / self.natoms
        # displayed mae_* are size-normalized but not pre-factor weighted
        mae_e = inv_n * np.mean(np.abs(de))
        mae_v = inv_n * np.mean(np.abs(dv))
        expected = (
            self.pref_e * mae_e
            + self.pref_f * np.mean(np.abs(df))
            + self.pref_v * mae_v
        )
        assert np.allclose(_np(loss), expected, atol=1e-12)
        assert np.allclose(_np(more["mae_e"]), mae_e, atol=1e-12)
        assert np.allclose(_np(more["mae_v"]), mae_v, atol=1e-12)

    def test_mae_force_uses_components_by_default(self) -> None:
        pred, label = self._inputs()
        _, _, more = self._call(self._loss(loss_func="mae"), pred, label)
        _, df, _ = self._residuals()
        assert np.allclose(_np(more["mae_f"]), np.mean(np.abs(df)), atol=1e-12)

    def test_mae_force_use_norm_is_per_atom_l2(self) -> None:
        pred, label = self._inputs()
        _, loss, more = self._call(
            self._loss(loss_func="mae", f_use_norm=True), pred, label
        )
        de, df, dv = self._residuals()
        inv_n = 1.0 / self.natoms
        norm_f = np.linalg.norm(df, axis=1)
        expected = (
            self.pref_e * inv_n * np.mean(np.abs(de))
            + self.pref_f * np.mean(norm_f)
            + self.pref_v * inv_n * np.mean(np.abs(dv))
        )
        assert np.allclose(_np(loss), expected, atol=1e-12)
        assert np.allclose(_np(more["mae_f"]), np.mean(norm_f), atol=1e-12)
        # the component-wise value differs, i.e. f_use_norm really changed the branch
        assert not np.allclose(np.mean(norm_f), np.mean(np.abs(df)), atol=1e-6)

    def test_rmse_definitions_are_kept(self) -> None:
        pred, label = self._inputs()
        de, df, dv = self._residuals()
        inv_n = 1.0 / self.natoms
        expected = {
            "rmse_e": np.sqrt(np.mean(np.square(de))) * inv_n,
            "rmse_f": np.sqrt(np.mean(np.square(df))),
            "rmse_v": np.sqrt(np.mean(np.square(dv))) * inv_n,
        }
        # rmse columns are only emitted by the mse branch; the mae variants
        # expose the mae counterparts instead (upstream behavior)
        _, _, more = self._call(self._loss(loss_func="mse"), pred, label)
        for key, value in expected.items():
            assert np.allclose(_np(more[key]), value, atol=1e-12), key
        mae_expected = {
            "mae_e": np.mean(np.abs(de)) * inv_n,
            "mae_f": np.mean(np.abs(df)),
            "mae_v": np.mean(np.abs(dv)) * inv_n,
        }
        for kwargs in ({"loss_func": "mae"}, {"loss_func": "mae", "f_use_norm": True}):
            _, _, more = self._call(self._loss(**kwargs), pred, label)
            for key in mae_expected:
                assert key in more, (kwargs, key)

    def test_huber_with_f_use_norm_uses_norm_residual(self) -> None:
        pred, label = self._inputs()
        _, loss, _ = self._call(
            self._loss(use_huber=True, f_use_norm=True, huber_delta=10.0), pred, label
        )
        _, df, _ = self._residuals()
        norm_f = np.linalg.norm(df, axis=1)
        # all residuals are below delta -> quadratic branch of the Huber loss
        expected_f = self.pref_f * np.mean(0.5 * np.square(norm_f))
        de, _, dv = self._residuals()
        inv_n = 1.0 / self.natoms
        expected = (
            self.pref_e * np.mean(0.5 * np.square(inv_n * de))
            + expected_f
            + self.pref_v * np.mean(0.5 * np.square(inv_n * dv))
        )
        assert np.allclose(_np(loss), expected, atol=1e-12)

    def test_zero_residual_and_single_atom_are_finite(self) -> None:
        pred, _ = self._inputs()
        # identical prediction and label -> all residuals vanish
        zero_pred = {key: value.clone() for key, value in pred.items()}
        zero_label = {
            **zero_pred,
            "find_energy": 1.0,
            "find_force": 1.0,
            "find_virial": 1.0,
        }
        _, loss, more = self._call(
            self._loss(loss_func="mae", f_use_norm=True), zero_pred, zero_label
        )
        assert np.isfinite(_np(loss))
        assert np.allclose(_np(loss), 0.0)
        for key in ("mae_e", "mae_f", "mae_v"):
            assert np.isfinite(_np(more[key])), key
        # single atom system (1 frame, 1 atom)
        torch = _torch()
        one_pred = {
            "energy": torch.zeros(1, 1, dtype=torch.float64),
            "force": torch.zeros(1, 3, dtype=torch.float64),
            "virial": torch.zeros(1, 9, dtype=torch.float64),
        }
        one_label = {
            "energy": torch.ones(1, 1, dtype=torch.float64),
            "find_energy": 1.0,
            "force": torch.tensor([[0.0, 3.0, 4.0]], dtype=torch.float64),
            "find_force": 1.0,
            "virial": torch.ones(1, 9, dtype=torch.float64),
            "find_virial": 1.0,
        }
        _, loss, more = self._call(
            self._loss(loss_func="mae", f_use_norm=True), one_pred, one_label, natoms=1
        )
        expected = self.pref_e * 1.0 + self.pref_f * 5.0 + self.pref_v * 1.0
        assert np.isfinite(_np(loss))
        assert np.allclose(_np(loss), expected, atol=1e-12)
        for key, value in more.items():
            if key != "rmse":
                assert np.isfinite(_np(value)), key

    def test_invalid_loss_func_rejected(self) -> None:
        with pytest.raises(ValueError, match="Invalid loss_func"):
            self._loss(loss_func="l1")

    def test_f_use_norm_requires_mae_or_huber(self) -> None:
        with pytest.raises(RuntimeError, match="f_use_norm can only be True"):
            self._loss(f_use_norm=True)
        # both allowed combinations must construct
        self._loss(loss_func="mae", f_use_norm=True)
        self._loss(use_huber=True, f_use_norm=True)
