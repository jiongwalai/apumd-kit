# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for the ported HybridMuon / AdaMuon optimizer (PyTorch backend).

These tests need a PyTorch installation; run them where ``deepmd`` PT
dependencies are available (``source/tests/pt`` suite).
"""

import json
import subprocess
import sys
import unittest
from collections.abc import (
    Iterator,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch
from dargs import (
    Argument,
)

from deepmd.pt.optimizer import (
    AdaMuonOptimizer,
    HybridMuonOptimizer,
)
from deepmd.pt.optimizer.hybrid_muon import (
    ADAM_EPS,
    NS_COEFF_FAST,
    NS_COEFF_POLISH,
    NS_EPS,
    NS_STEPS_FAST,
    NS_STEPS_POLISH,
    TRITON_AVAILABLE,
    get_adam_route,
    get_effective_shape,
    get_matrix_view_shape,
)
from deepmd.utils import (
    argcheck,
)


@pytest.fixture(autouse=True)
def _cpu_device() -> Iterator[None]:
    with torch.device("cpu"):
        yield


# Optimizer block of ``_data/eight_exp_meta/tanh_wsd_auto2048/out.json``.
# Kept inline so the test also runs when the archived metadata is not shipped.
ARCHIVED_OPTIMIZER = {
    "type": "HybridMuon",
    "weight_decay": 0.001,
    "momentum": 0.95,
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "lr_adjust": 0.0,
    "lr_adjust_coeff": 0.18,
    "muon_mode": "slice",
    "enable_gram": True,
    "flash_muon": True,
    "magma_muon": True,
}

ARCHIVE_JSON = (
    Path(__file__).resolve().parents[3]
    / "_data"
    / "eight_exp_meta"
    / "tanh_wsd_auto2048"
    / "out.json"
)


def bf16_round(array) -> np.ndarray:
    """Round a float32 array to bfloat16 precision (round-half-to-even)."""
    values = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
    bits = values.view(np.uint32).astype(np.uint64)
    bits = bits + np.uint64(0x7FFF) + ((bits >> np.uint64(16)) & np.uint64(1))
    return (bits & np.uint64(0xFFFF0000)).astype(np.uint32).view(np.float32)


def newton_schulz_reference(matrix: np.ndarray) -> np.ndarray:
    """NumPy port of ``_batched_newton_schulz_orth`` for a single matrix."""
    x = bf16_round(matrix).astype(np.float64)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = np.swapaxes(x, -2, -1)
    norm = np.sqrt(np.sum(np.square(x), axis=(-2, -1), keepdims=True))
    x = bf16_round(x / np.maximum(norm, NS_EPS)).astype(np.float64)
    schedule = [(NS_COEFF_FAST, NS_STEPS_FAST), (NS_COEFF_POLISH, NS_STEPS_POLISH)]
    for (a, b, c), n_steps in schedule:
        for _ in range(n_steps):
            gram = bf16_round(x @ np.swapaxes(x, -2, -1)).astype(np.float64)
            update = bf16_round(b * gram + c * (gram @ gram)).astype(np.float64)
            x = bf16_round(a * x + update @ x).astype(np.float64)
    if transposed:
        x = np.swapaxes(x, -2, -1)
    return x.astype(np.float32)


def muon_reference(
    param: np.ndarray,
    grads: list[np.ndarray],
    lr: float,
    momentum: float,
    lr_adjust_coeff: float,
) -> np.ndarray:
    """NumPy reference of the HybridMuon Muon route (match-RMS, no decay)."""
    rows, cols = param.shape[-2], param.shape[-1]
    scale = lr_adjust_coeff * float(np.sqrt(max(rows, cols)))
    weight = np.float32(momentum)
    buffer = np.zeros_like(param, dtype=np.float32)
    result = param.astype(np.float32).copy()
    for grad in grads:
        grad = grad.astype(np.float32)
        buffer = buffer + (np.float32(1.0) - weight) * (grad - buffer)
        update = grad + weight * (buffer - grad)
        orth = bf16_round(newton_schulz_reference(update))
        delta = bf16_round(orth * np.float32(scale))
        result = result + np.float32(-lr) * delta
    return result


def adam_reference(
    param: np.ndarray,
    grads: list[np.ndarray],
    lr: float,
    betas: tuple[float, float],
) -> np.ndarray:
    """NumPy reference of the HybridMuon Adam route (1D params, no decay)."""
    beta1, beta2 = np.float32(betas[0]), np.float32(betas[1])
    exp_avg = np.zeros_like(param, dtype=np.float32)
    exp_avg_sq = np.zeros_like(param, dtype=np.float32)
    beta1_pow = np.float32(1.0)
    beta2_pow = np.float32(1.0)
    result = param.astype(np.float32).copy()
    for grad in grads:
        grad = grad.astype(np.float32)
        beta1_pow *= beta1
        beta2_pow *= beta2
        exp_avg = exp_avg + (np.float32(1.0) - beta1) * (grad - exp_avg)
        exp_avg_sq = exp_avg_sq + (np.float32(1.0) - beta2) * (grad * grad - exp_avg_sq)
        bias_corr1 = np.float32(1.0) - beta1_pow
        bias_corr2 = np.float32(1.0) - beta2_pow
        step_size = np.float32(lr) / bias_corr1
        denom = np.sqrt(exp_avg_sq / bias_corr2) + np.float32(ADAM_EPS)
        result = result - step_size * (exp_avg / denom)
    return result


class TestHybridMuonRouting(unittest.TestCase):
    def test_name_and_shape_routing(self) -> None:
        self.assertEqual(get_adam_route("model.fitting.b"), "adam")
        self.assertEqual(get_adam_route("model.fitting.bias_atom_e"), "adam")
        self.assertEqual(get_adam_route("model.descriptor.adam_gamma"), "adam")
        self.assertEqual(get_adam_route("model.descriptor.adamw_scale"), "adamw")
        self.assertEqual(get_adam_route("model.descriptor.w"), "muon")

        self.assertEqual(get_effective_shape((1, 4, 1, 5)), (4, 5))
        self.assertEqual(get_effective_shape((1, 1)), (1,))
        self.assertEqual(get_matrix_view_shape((4, 5), "slice"), (1, 4, 5))
        self.assertEqual(get_matrix_view_shape((2, 4, 5), "slice"), (2, 4, 5))
        self.assertEqual(get_matrix_view_shape((2, 4, 5), "flat"), (1, 8, 5))
        self.assertIsNone(get_matrix_view_shape((2, 4, 5), "2d"))

    def test_optimizer_routing_table(self) -> None:
        class Tiny(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w2 = torch.nn.Parameter(torch.zeros(4, 5))
                self.w3 = torch.nn.Parameter(torch.zeros(2, 4, 5))
                self.bias = torch.nn.Parameter(torch.zeros(5))
                self.adam_scale = torch.nn.Parameter(torch.zeros(2, 3))
                self.adamw_gain = torch.nn.Parameter(torch.zeros(2, 3))

        module = Tiny()
        optimizer = HybridMuonOptimizer(
            module.parameters(),
            lr=1e-3,
            enable_gram=False,
            flash_muon=False,
            magma_muon=False,
            muon_mode="slice",
            named_parameters=tuple(module.named_parameters()),
        )
        optimizer._build_param_routing()
        routing = optimizer._routing[0]

        def names(entries: list[dict]) -> set[str]:
            return {entry["name"] for entry in entries}

        self.assertEqual(names(routing["muon_params"]), {"w2", "w3"})
        self.assertEqual(names(routing["adam_no_decay"]), {"bias", "adam_scale"})
        self.assertEqual(names(routing["adam_decay"]), {"adamw_gain"})


class TestHybridMuonNumerics(unittest.TestCase):
    def setUp(self) -> None:
        self.lr = 2e-4
        self.momentum = 0.95
        self.betas = (0.9, 0.95)
        self.lr_adjust_coeff = 0.18
        rng = np.random.default_rng(20261128)
        self.weight0 = rng.standard_normal((4, 3)).astype(np.float32)
        self.bias0 = rng.standard_normal((3,)).astype(np.float32)
        self.weight_grads = [
            rng.standard_normal((4, 3)).astype(np.float32) for _ in range(3)
        ]
        self.bias_grads = [
            rng.standard_normal((3,)).astype(np.float32) for _ in range(3)
        ]

    def _make_optimizer(self, params):
        return HybridMuonOptimizer(
            params,
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=0.0,
            adam_betas=self.betas,
            lr_adjust=0.0,
            lr_adjust_coeff=self.lr_adjust_coeff,
            muon_mode="2d",
            enable_gram=False,
            flash_muon=False,
            magma_muon=False,
            use_foreach=False,
        )

    def test_three_steps_match_numpy_reference(self) -> None:
        weight = torch.nn.Parameter(torch.from_numpy(self.weight0.copy()))
        bias = torch.nn.Parameter(torch.from_numpy(self.bias0.copy()))
        optimizer = self._make_optimizer([{"params": [weight, bias]}])
        for weight_grad, bias_grad in zip(
            self.weight_grads, self.bias_grads, strict=True
        ):
            weight.grad = torch.from_numpy(weight_grad.copy())
            bias.grad = torch.from_numpy(bias_grad.copy())
            optimizer.step()

        expected_weight = muon_reference(
            self.weight0,
            self.weight_grads,
            self.lr,
            self.momentum,
            self.lr_adjust_coeff,
        )
        expected_bias = adam_reference(self.bias0, self.bias_grads, self.lr, self.betas)
        # bfloat16 Newton-Schulz is emulated in the numpy reference, so a
        # one ulp difference in the orthogonalised matrix is expected.
        np.testing.assert_allclose(
            weight.detach().cpu().numpy(), expected_weight, rtol=0.0, atol=2e-6
        )
        np.testing.assert_allclose(
            bias.detach().cpu().numpy(), expected_bias, rtol=0.0, atol=2e-6
        )

    def test_slice_mode_is_per_slice(self) -> None:
        rng = np.random.default_rng(7)
        param3 = rng.standard_normal((2, 4, 3)).astype(np.float32)
        grads3 = [rng.standard_normal((2, 4, 3)).astype(np.float32) for _ in range(2)]
        param3_t = torch.nn.Parameter(torch.from_numpy(param3.copy()))
        optimizer = HybridMuonOptimizer(
            [param3_t],
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=0.0,
            adam_betas=self.betas,
            lr_adjust=0.0,
            lr_adjust_coeff=self.lr_adjust_coeff,
            muon_mode="slice",
            enable_gram=False,
            flash_muon=False,
            magma_muon=False,
            use_foreach=False,
        )
        for grad in grads3:
            param3_t.grad = torch.from_numpy(grad.copy())
            optimizer.step()

        expected = []
        for index in range(param3.shape[0]):
            slice_param = torch.nn.Parameter(torch.from_numpy(param3[index].copy()))
            slice_optimizer = HybridMuonOptimizer(
                [slice_param],
                lr=self.lr,
                momentum=self.momentum,
                weight_decay=0.0,
                adam_betas=self.betas,
                lr_adjust=0.0,
                lr_adjust_coeff=self.lr_adjust_coeff,
                muon_mode="2d",
                enable_gram=False,
                flash_muon=False,
                magma_muon=False,
                use_foreach=False,
            )
            for grad in grads3:
                slice_param.grad = torch.from_numpy(grad[index].copy())
                slice_optimizer.step()
            expected.append(slice_param.detach().numpy())
        np.testing.assert_allclose(
            param3_t.detach().numpy(), np.stack(expected), rtol=0.0, atol=1e-6
        )

    def test_state_dict_round_trip(self) -> None:
        weight0 = torch.from_numpy(self.weight0.copy())
        bias0 = torch.from_numpy(self.bias0.copy())
        weight = torch.nn.Parameter(weight0.clone())
        bias = torch.nn.Parameter(bias0.clone())
        optimizer = self._make_optimizer([{"params": [weight, bias]}])
        for index in range(2):
            weight.grad = torch.from_numpy(self.weight_grads[index].copy())
            bias.grad = torch.from_numpy(self.bias_grads[index].copy())
            optimizer.step()
        state = deepcopy(optimizer.state_dict())

        restored_weight = torch.nn.Parameter(weight0.clone())
        restored_bias = torch.nn.Parameter(bias0.clone())
        restored = self._make_optimizer([{"params": [restored_weight, restored_bias]}])
        for index in range(2):
            restored_weight.grad = torch.from_numpy(self.weight_grads[index].copy())
            restored_bias.grad = torch.from_numpy(self.bias_grads[index].copy())
            restored.step()
        restored.load_state_dict(state)

        weight.grad = torch.from_numpy(self.weight_grads[2].copy())
        bias.grad = torch.from_numpy(self.bias_grads[2].copy())
        optimizer.step()
        restored_weight.grad = torch.from_numpy(self.weight_grads[2].copy())
        restored_bias.grad = torch.from_numpy(self.bias_grads[2].copy())
        restored.step()

        self.assertTrue(torch.equal(weight.detach(), restored_weight.detach()))
        self.assertTrue(torch.equal(bias.detach(), restored_bias.detach()))

    def test_adamuon_step_is_finite(self) -> None:
        weight = torch.nn.Parameter(torch.from_numpy(self.weight0.copy()))
        bias = torch.nn.Parameter(torch.from_numpy(self.bias0.copy()))
        optimizer = AdaMuonOptimizer(
            [weight, bias],
            lr=self.lr,
            momentum=self.momentum,
            adam_betas=self.betas,
        )
        for weight_grad, bias_grad in zip(
            self.weight_grads, self.bias_grads, strict=True
        ):
            weight.grad = torch.from_numpy(weight_grad.copy())
            bias.grad = torch.from_numpy(bias_grad.copy())
            optimizer.step()
        self.assertFalse(torch.isnan(weight.detach()).any())
        self.assertTrue(torch.isfinite(weight.detach()).all())
        self.assertTrue(torch.isfinite(bias.detach()).all())
        self.assertFalse(torch.equal(weight.detach(), torch.from_numpy(self.weight0)))


class TestOptimizerSchema(unittest.TestCase):
    def _normalize_optimizer(self, optimizer: dict) -> dict:
        base = Argument("base", dict, [argcheck.optimizer_args()])
        data = base.normalize_value({"optimizer": optimizer}, trim_pattern="_*")
        base.check_value(data, strict=True)
        return data["optimizer"]

    def test_plugins_registered(self) -> None:
        names = [arg.name for arg in argcheck.opt_args_plugin.get_all_argument()]
        self.assertEqual(names, ["Adam", "AdamW", "LKF", "AdaMuon", "HybridMuon"])

    def test_defaults_match_archived_out_json(self) -> None:
        normalized = self._normalize_optimizer(
            {"type": "HybridMuon", "weight_decay": 0.001}
        )
        self.assertEqual(normalized, ARCHIVED_OPTIMIZER)
        if ARCHIVE_JSON.is_file():
            archived = json.loads(ARCHIVE_JSON.read_text(encoding="utf-8"))["optimizer"]
            self.assertEqual(set(normalized), set(archived))
            for key, value in archived.items():
                self.assertIs(type(normalized[key]), type(value), key)
                self.assertEqual(normalized[key], value, key)

    def test_optimizer_absent_keeps_previous_behaviour(self) -> None:
        base = Argument("base", dict, [argcheck.optimizer_args()])
        self.assertNotIn("optimizer", base.normalize_value({}, trim_pattern="_*"))
        self.assertEqual(
            self._normalize_optimizer({})["type"],
            "Adam",
        )
        with self.assertRaises(Exception):
            self._normalize_optimizer({"type": "NotAnOptimizer"})

    def test_top_level_schema_contains_optimizer(self) -> None:
        names = [arg.name for arg in argcheck.gen_args()]
        self.assertIn("optimizer", names)


class TestTritonOptional(unittest.TestCase):
    def test_module_works_without_triton(self) -> None:
        script = "\n".join(
            [
                "import sys",
                "class Blocker:",
                "    def find_spec(self, fullname, path=None, target=None):",
                "        if fullname == 'triton' or fullname.startswith('triton.'):",
                "            raise ImportError('blocked')",
                "        return None",
                "sys.meta_path.insert(0, Blocker())",
                "import torch",
                "from deepmd.pt.optimizer.hybrid_muon import TRITON_AVAILABLE",
                "from deepmd.pt.optimizer import HybridMuonOptimizer",
                "assert TRITON_AVAILABLE is False",
                "p = torch.nn.Parameter(torch.ones(3, 4))",
                "opt = HybridMuonOptimizer([p], lr=1e-3, flash_muon=True, enable_gram=False)",
                "p.grad = torch.ones(3, 4)",
                "opt.step()",
                "assert torch.isfinite(p.detach()).all()",
                "print('ok')",
            ]
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)

    def test_triton_flag_matches_import(self) -> None:
        try:
            import triton  # noqa: F401
        except ImportError:
            self.assertFalse(TRITON_AVAILABLE)
        else:
            self.assertIsInstance(TRITON_AVAILABLE, bool)


if __name__ == "__main__":
    unittest.main()
