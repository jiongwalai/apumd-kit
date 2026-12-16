# SPDX-License-Identifier: LGPL-3.0-or-later
"""S1 small radial table tests (coarsened mixed-precision packed rows).

Builds the synthetic compact-canonical system of the P1 suite with a smooth
tabulated network (a production-shaped 3-layer tanh embedding with residual
skips) and checks, at the torch.ops level:

* the from-table resampler: a k=1 rebuild reproduces the production rows,
  and the 16x coarsened rebuild stays close to the analytic network at the
  radii the system actually visits;
* the packing roundtrip: pack -> unpack is exactly the mixed-precision
  coefficient set (c0/c1 fp32-exact, c2..c5 fp16 rounding);
* the forward / backward / force scans agree between the coarsened
  fp32 small table and the production fp32 table within the S1 envelope
  (the master operators take the fp32 table; the packed uint8 serving
  format is covered by the roundtrip and resolver tests below);
* the legacy fp32 path is untouched: two runs stay bitwise equal and the
  packed route is served only under ``DP_TABLE_SMALL`` with small-table
  data present (the resolver gate);
* determinism of the small-table scans (bitwise across repeats).
"""

import os
import unittest

import numpy as np
import torch

from .test_dpa1_canonical_p1 import (
    CanonicalCase,
    _load_ops,
)

from deepmd.kernels.cuda.dpa1.small_table import (
    pack_small_table,
    rebuild_small_table,
    resolve_compress_table,
    small_table_enabled,
    unpack_small_table,
)

COARSEN = 16


class SmoothNet:
    """A production-shaped embedding net with analytic derivatives."""

    def __init__(self, width: int, seed: int = 20261202) -> None:
        gen = torch.Generator().manual_seed(seed)
        # tests.pt pins an intentionally-invalid default CUDA device, so
        # every tensor here is created on the CPU explicitly.
        cpu = torch.device("cpu")
        self.w0 = torch.randn(
            1, width, generator=gen, dtype=torch.float64, device=cpu
        ) * (0.5 / width**0.5)
        self.b0 = (
            torch.randn(width, generator=gen, dtype=torch.float64, device=cpu) * 0.1
        )
        self.w1 = torch.randn(
            width, width, generator=gen, dtype=torch.float64, device=cpu
        ) * (0.5 / width**0.5)
        self.b1 = (
            torch.randn(width, generator=gen, dtype=torch.float64, device=cpu) * 0.1
        )
        self.w2 = torch.randn(
            width, width, generator=gen, dtype=torch.float64, device=cpu
        ) * (0.5 / width**0.5)
        self.b2 = (
            torch.randn(width, generator=gen, dtype=torch.float64, device=cpu) * 0.1
        )
        self.width = width

    def derivatives(self, xx: torch.Tensor):
        """Value / slope / curvature, all (N, W), fp64 with skips."""
        h1 = torch.tanh(xx[:, None] @ self.w0 + self.b0)
        a2 = torch.tanh(h1 @ self.w1 + self.b1)
        h2 = a2 + h1
        a3 = torch.tanh(h2 @ self.w2 + self.b2)
        y = a3 + h2
        d1 = 1.0 - h1 * h1
        d2 = 1.0 - a2 * a2
        d3 = 1.0 - a3 * a3
        w0r = self.w0[0, :]
        dh1 = d1 * w0r[None, :]
        d2h1 = (-2.0 * h1 * d1) * (w0r * w0r)[None, :]
        dt2 = dh1 @ self.w1
        dt2xx = d2h1 @ self.w1
        dh2 = dt2 * d2 + dh1
        d2h2 = (d2 * dt2xx - 2.0 * a2 * d2 * dt2 * dt2) + d2h1
        dt3 = dh2 @ self.w2
        dt3xx = d2h2 @ self.w2
        slope = dt3 * d3 + dh2
        curvature = (d3 * dt3xx - 2.0 * a3 * d3 * dt3 * dt3) + d2h2
        return y, slope, curvature


def fit_quintic(value, slope, curvature, h):
    """Rows [v0, s0, a0/2, c3, c4, c5] of consecutive knots, spacing h."""
    v0, s0, a0 = value[:-1], slope[:-1], curvature[:-1]
    v1, s1, a1 = value[1:], slope[1:], curvature[1:]
    rhs = torch.stack(
        [
            v1 - (v0 + s0 * h + 0.5 * a0 * h * h),
            s1 - (s0 + a0 * h),
            a1 - a0,
        ],
        dim=0,
    )
    matrix = torch.tensor(
        [
            [h**3, h**4, h**5],
            [3 * h**2, 4 * h**3, 5 * h**4],
            [6 * h, 12 * h**2, 20 * h**3],
        ],
        dtype=torch.float64,
        device="cpu",
    )
    c345 = torch.einsum("ij,jkw->ikw", torch.linalg.inv(matrix), rhs)
    return torch.stack([v0, s0, 0.5 * a0, c345[0], c345[1], c345[2]], dim=-1)


class SmallTableCase(CanonicalCase):
    """The P1 synthetic system over a smooth tabulated network."""

    def __init__(self, device: torch.device) -> None:
        super().__init__(device)
        # Production-like strides (0.01 / 0.1): the fine 0.002 grid of the
        # base case makes the quintic fit's high coefficients an
        # ill-conditioned read of the fp32 rounding (their value
        # contribution cancels the amplification, but the coefficient
        # parities below are cleaner at the production geometry).
        self.stride0 = 0.01
        self.stride1 = 0.1
        self.net = SmoothNet(self.width)
        n0 = round((self.upper - self.lower) / self.stride0)
        n1 = round((self.table_max - self.upper) / self.stride1)
        fine = (
            self.lower
            + (self.upper - self.lower)
            * torch.arange(n0 + 1, dtype=torch.float64, device="cpu")
            / n0
        )
        coarse = (
            self.upper
            + (self.table_max - self.upper)
            * torch.arange(n1 + 1, dtype=torch.float64, device="cpu")
            / n1
        )
        knots = torch.cat([fine, coarse[1:]])
        value, slope, curvature = self.net.derivatives(knots)
        rows = torch.cat(
            [
                fit_quintic(
                    value[: n0 + 1],
                    slope[: n0 + 1],
                    curvature[: n0 + 1],
                    (self.upper - self.lower) / n0,
                ),
                fit_quintic(
                    value[n0:],
                    slope[n0:],
                    curvature[n0:],
                    (self.table_max - self.upper) / n1,
                ),
            ],
            dim=0,
        )
        self.production_rows = rows.reshape(n0 + n1, -1)
        self.table = self.production_rows.to(torch.float32).to(device)
        self.info = [
            self.lower,
            self.upper,
            self.table_max,
            self.stride0,
            self.stride1,
            -1.0,
        ]
        self.small_rows, self.small_info = rebuild_small_table(
            self.table.cpu(), self.info, coarsen=COARSEN
        )
        # The master graph operators take the fp32 table; the packed uint8
        # artifact (the freeze-time serving format of the panel scans) is
        # exercised by the pack/unpack roundtrip and the resolver tests.
        self.small_table = self.small_rows.to(torch.float32).to(device)
        self.small_packed = pack_small_table(self.small_rows)

    def segments(self, small: bool):
        info = self.small_info if small else self.info
        return tuple(float(v) for v in info[:5])

    def compress(self, table, segments):
        lower, upper, table_max, stride0, stride1 = segments
        descriptor, _rotation, moment = torch.ops.deepmd.dpa1_canonical_compress(
            self.edge_vec,
            self.source,
            self.destination_row_ptr,
            self.atype,
            self.type_embedding,
            self.mean,
            self.inverse_stddev,
            self.degree_gain,
            table,
            self.gate_table,
            0,
            0,
            0,
            1,
            self.axis,
            lower,
            upper,
            table_max,
            stride0,
            stride1,
            self.rcut,
            self.rcut_smooth,
            1e-8,
            self.nnei,
            4,
        )
        return descriptor, moment

    def compress_backward(self, dgrad, moment, table, segments):
        lower, upper, table_max, stride0, stride1 = segments
        return torch.ops.deepmd.dpa1_canonical_compress_backward(
            dgrad,
            None,
            moment,
            self.edge_vec,
            self.source,
            self.destination_row_ptr,
            self.atype,
            self.mean,
            self.inverse_stddev,
            self.degree_gain,
            table,
            self.gate_table,
            0,
            1,
            self.axis,
            lower,
            upper,
            table_max,
            stride0,
            stride1,
            self.rcut,
            self.rcut_smooth,
            1e-8,
            self.nnei,
        )

    def fold(self, dgrad, moment, table, segments, want_atom_virial=True):
        lower, upper, table_max, stride0, stride1 = segments
        return torch.ops.deepmd.dpa1_canonical_force_virial(
            dgrad,
            moment,
            self.edge_vec,
            self.source,
            self.destination_row_ptr,
            self.atype,
            self.mean,
            self.inverse_stddev,
            self.degree_gain,
            table,
            self.gate_table,
            0,
            1,
            self.axis,
            lower,
            upper,
            table_max,
            stride0,
            stride1,
            self.rcut,
            self.rcut_smooth,
            1e-8,
            self.nnei,
            self.n_node,
            want_atom_virial,
        )


def _radii(case) -> torch.Tensor:
    return case.edge_vec.norm(dim=-1)[: case.nedges]


def _table_values(coeff_rows, segments, radii):
    """Quintic lookup of packed coefficient rows at radii (fp64)."""
    lower, upper, table_max, stride0, stride1 = segments
    rows = coeff_rows.reshape(coeff_rows.shape[0], -1, 6)
    n0 = round((upper - lower) / stride0)
    x = radii.to(torch.float64)
    below = x < upper
    idx_f = torch.floor((x - lower) / stride0).long().clamp_(0, n0 - 1)
    idx_c = (n0 + torch.floor((x - upper) / stride1).long()).clamp_(
        n0, rows.shape[0] - 1
    )
    idx = torch.where(below, idx_f, idx_c)
    base = torch.where(
        below,
        lower + idx_f.to(torch.float64) * stride0,
        upper + (idx_c.to(torch.float64) - n0) * stride1,
    )
    over = (x - table_max).clamp(min=0.0)
    d = torch.where(x < lower, torch.zeros_like(x), x - base)
    d = torch.where(x >= table_max, torch.zeros_like(x), d)
    d = d.unsqueeze(-1)
    c = rows[idx]
    value = (
        c[..., 0]
        + (
            c[..., 1]
            + (c[..., 2] + (c[..., 3] + (c[..., 4] + c[..., 5] * d) * d) * d) * d
        )
        * d
    )
    slope = (
        c[..., 1]
        + (
            2 * c[..., 2]
            + (3 * c[..., 3] + (4 * c[..., 4] + 5 * c[..., 5] * d) * d) * d
        )
        * d
    )
    return value + slope * torch.where(x < lower, x - lower, over).unsqueeze(-1)


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestSmallTableBuild(unittest.TestCase):
    """The python-side rebuild and packing against the analytic network."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.case = SmallTableCase(torch.device("cuda"))

    def test_k1_rebuild_reproduces_rows(self) -> None:
        rows, info = rebuild_small_table(
            self.case.table.cpu(), self.case.info, coarsen=1
        )
        # The knot coefficients (c0/c1/c2) must come back at the fp32
        # rounding of the input; the high coefficients of a fine grid are
        # the ill-conditioned leg of the quintic fit (their h^3..h^5
        # weighting cancels the amplification), so the parity that matters
        # -- and the one the criteria certified -- is at the evaluated
        # values.
        knot_err = (
            (
                rows.reshape(-1, self.case.width, 6)[..., :3]
                - self.case.production_rows.reshape(-1, self.case.width, 6)[..., :3]
            )
            .abs()
            .max()
        )
        scale = self.case.production_rows[..., : self.case.width * 3].abs().max()
        self.assertLess(
            knot_err.item(),
            1e-6 * scale.item(),
            "k=1 knot coefficients must survive the round trip",
        )
        radii = _radii(self.case).cpu()
        values = _table_values(rows, tuple(float(v) for v in info[:5]), radii)
        reference = _table_values(
            self.case.production_rows, self.case.segments(small=False), radii
        )
        value_scale = reference.abs().max()
        self.assertLess(
            (values - reference).abs().max().item(),
            1e-6 * value_scale.item(),
            "k=1 rebuild must reproduce the production semantics",
        )

    def test_pack_unpack_roundtrip(self) -> None:
        packed = pack_small_table(self.case.small_rows)
        decoded = unpack_small_table(packed).reshape(-1, self.case.width, 6)
        reference = self.case.small_rows.reshape(-1, self.case.width, 6)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(packed.shape[1], 16 * self.case.width)
        # c0/c1 keep the fp32 bits; c2..c5 keep the fp16 rounding.
        self.assertTrue(
            torch.equal(decoded[..., :2], reference[..., :2].to(torch.float32)),
            "c0/c1 must be fp32-exact",
        )
        self.assertTrue(
            torch.equal(decoded[..., 2:], reference[..., 2:].to(torch.float16).float()),
            "c2..c5 must be the fp16 rounding",
        )

    def test_small_table_accuracy_at_system_radii(self) -> None:
        radii = _radii(self.case).cpu()
        truth = self.case.net.derivatives(radii.to(torch.float64))[0]
        scale = truth.abs().max()
        small = _table_values(
            unpack_small_table(self.case.small_packed).to(torch.float64),
            self.case.segments(small=True),
            radii,
        )
        full = _table_values(
            self.case.production_rows, self.case.segments(small=False), radii
        )
        err_small = (small - truth).abs().max()
        err_full = (full - truth).abs().max()
        # The coarsening costs ~1e-9 and the fp16 members lift the total to
        # the E0 level; both sit far below the compression envelope.
        self.assertLess(
            err_small.item(), 1e-4 * scale.item(), "small table vs analytic network"
        )
        self.assertLess(
            err_full.item(), 1e-6 * scale.item(), "production table vs analytic network"
        )


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestSmallTableScans(unittest.TestCase):
    """Forward / backward / force parity between the two table formats."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.case = SmallTableCase(torch.device("cuda"))
        cls.full_segments = cls.case.segments(small=False)
        cls.small_segments = cls.case.segments(small=True)
        cls.descriptor_full, cls.moment_full = cls.case.compress(
            cls.case.table, cls.full_segments
        )
        cls.descriptor_small, cls.moment_small = cls.case.compress(
            cls.case.small_table, cls.small_segments
        )
        torch.manual_seed(20261203)
        cls.dgrad = (
            torch.rand(cls.descriptor_full.shape, device="cuda")
            * 0.01
            * cls.case.dgrad_scale
        )

    def test_forward_close_to_full(self) -> None:
        scale = self.descriptor_full.abs().max()
        err = (self.descriptor_small - self.descriptor_full).abs().max()
        self.assertLess(
            err.item(),
            2e-4 * scale.item(),
            f"descriptor parity small vs full: {err.item():.3e} "
            f"(scale {scale.item():.3e})",
        )
        err_m = (self.moment_small - self.moment_full).abs().max()
        self.assertLess(
            err_m.item(),
            2e-4 * self.moment_full.abs().max().item(),
            "moment parity small vs full",
        )

    def test_backward_close_to_full(self) -> None:
        grad_full = self.case.compress_backward(
            self.dgrad, self.moment_full, self.case.table, self.full_segments
        )
        grad_small = self.case.compress_backward(
            self.dgrad,
            self.moment_small,
            self.case.small_table,
            self.small_segments,
        )
        scale = grad_full.abs().max()
        err = (grad_small - grad_full).abs().max()
        self.assertLess(
            err.item(),
            2e-3 * scale.item(),
            f"edge-gradient parity small vs full: {err.item():.3e} "
            f"(scale {scale.item():.3e})",
        )

    def test_force_close_to_full(self) -> None:
        force_full, virial_full, _atom_virial_full = self.case.fold(
            self.dgrad, self.moment_full, self.case.table, self.full_segments
        )
        force_small, virial_small, _atom_virial_small = self.case.fold(
            self.dgrad,
            self.moment_small,
            self.case.small_table,
            self.small_segments,
        )
        scale = force_full.abs().max()
        err = (force_small - force_full).abs().max()
        self.assertLess(
            err.item(),
            2e-3 * scale.item(),
            f"force parity small vs full: {err.item():.3e} (scale {scale.item():.3e})",
        )
        self.assertLess(
            (virial_small - virial_full).abs().max().item(),
            2e-3 * virial_full.abs().max().item(),
            "virial parity small vs full",
        )

    def test_small_scans_are_deterministic(self) -> None:
        descriptor_a, moment_a = self.case.compress(
            self.case.small_table, self.small_segments
        )
        descriptor_b, moment_b = self.case.compress(
            self.case.small_table, self.small_segments
        )
        self.assertTrue(torch.equal(descriptor_a, descriptor_b))
        self.assertTrue(torch.equal(moment_a, moment_b))

    def test_legacy_path_is_bitwise_stable(self) -> None:
        descriptor_a, moment_a = self.case.compress(self.case.table, self.full_segments)
        descriptor_b, moment_b = self.case.compress(self.case.table, self.full_segments)
        self.assertTrue(torch.equal(descriptor_a, descriptor_b))
        self.assertTrue(torch.equal(moment_a, moment_b))
        self.assertTrue(
            torch.equal(descriptor_a, self.descriptor_full),
            "the fp32 path must not depend on the small-table code",
        )


class _FakeSe:
    def __init__(self, small_rows, small_info) -> None:
        self.compress_small_data = [small_rows]
        self.compress_small_info = [torch.tensor(small_info, device="cpu")]


class _FakeDesc:
    def __init__(self, table, info, small=None) -> None:
        self.compress_data = [table]
        self.compress_info = [torch.tensor(info, device="cpu")]
        self.se_atten = (
            _FakeSe(small[0], small[1]) if small is not None else _FakeSe(0, [0])
        )
        # No small data: the attribute is absent, like an untouched
        # descriptor.
        if small is None:
            del self.se_atten.compress_small_data
            del self.se_atten.compress_small_info


class TestSmallTableRoute(unittest.TestCase):
    """The opt-in resolver: artifact data plus ``DP_TABLE_SMALL``."""

    def setUp(self) -> None:
        self.table = torch.randn(64, 6 * 8, device="cpu")
        self.info = [0.5, 5.5, 6.5, 0.002, 0.025, -1.0]
        self.packed = pack_small_table(torch.randn(64, 8, 6, device="cpu"))
        self.small_info = [0.5, 5.5, 6.5, 0.032, 0.33, -1.0, 1.0, 0.002, 0.025]
        self._old = os.environ.pop("DP_TABLE_SMALL", None)

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("DP_TABLE_SMALL", None)
        else:
            os.environ["DP_TABLE_SMALL"] = self._old

    def test_default_off_serves_production(self) -> None:
        desc = _FakeDesc(self.table, self.info, (self.packed, self.small_info))
        table, segments = resolve_compress_table(desc)
        self.assertIs(table, self.table)
        self.assertEqual(segments, tuple(float(np.float32(v)) for v in self.info[:5]))

    def test_on_serves_small(self) -> None:
        os.environ["DP_TABLE_SMALL"] = "1"
        desc = _FakeDesc(self.table, self.info, (self.packed, self.small_info))
        table, segments = resolve_compress_table(desc)
        self.assertIs(table, self.packed)
        self.assertEqual(
            segments, tuple(float(np.float32(v)) for v in self.small_info[:5])
        )
        self.assertTrue(small_table_enabled())

    def test_on_without_data_serves_production(self) -> None:
        os.environ["DP_TABLE_SMALL"] = "1"
        desc = _FakeDesc(self.table, self.info)
        table, segments = resolve_compress_table(desc)
        self.assertIs(table, self.table)
        self.assertEqual(segments, tuple(float(np.float32(v)) for v in self.info[:5]))


if __name__ == "__main__":
    unittest.main()
