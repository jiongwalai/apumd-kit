# SPDX-License-Identifier: LGPL-3.0-or-later
"""P2b canonical DPA1 scan-variant tests (row split 8, folded/slotted gate
loading).

Builds the shared synthetic compact-canonical graph and checks, at the
torch.ops level:

* the eight-warp row split (P2b.1) matches the single-warp reference the way
  the two- and four-warp splits of P2.3 do (fp32 moments within rounding,
  folded force words within the fixed-point resolution), and its outputs are
  bitwise reproducible run over run;
* the launch-tuning table accepts and installs an eight-warp entry (it must
  name a 256-thread block) and rejects one naming a 128-thread block;
* the folded (one type) and slotted (four types) gate loading (P2b.2) leaves
  every output bit of the pairwise per-edge lookup unchanged, and a system
  of more than eight types falls back to the pairwise scan;
* the L2 bond prefetch (P2b.3) leaves every output bit unchanged as well
  (a cache hint cannot change a result);
* the SVD low-rank radial analysis (P2b.5) adopts a rank-exact table and
  rejects a random one, and the low-rank artifacts reproduce the knots.
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .test_dpa1_canonical_p1 import (
    CanonicalCase,
    _load_ops,
)


def _forward(case):
    return torch.ops.deepmd.dpa1_canonical_compress(
        case.edge_vec,
        case.source,
        case.destination_row_ptr,
        case.atype,
        case.type_embedding,
        case.mean,
        case.inverse_stddev,
        case.degree_gain,
        case.table,
        case.gate_table,
        0,
        0,
        0,
        1,
        case.axis,
        case.lower,
        case.upper,
        case.table_max,
        case.stride0,
        case.stride1,
        case.rcut,
        case.rcut_smooth,
        1e-8,
        case.nnei,
        4,
    )


def _fold(case, dgrad, moment):
    return torch.ops.deepmd.dpa1_canonical_force_virial(
        dgrad,
        moment,
        case.edge_vec,
        case.source,
        case.destination_row_ptr,
        case.atype,
        case.mean,
        case.inverse_stddev,
        case.degree_gain,
        case.table,
        case.gate_table,
        0,
        1,
        case.axis,
        case.lower,
        case.upper,
        case.table_max,
        case.stride0,
        case.stride1,
        case.rcut,
        case.rcut_smooth,
        1e-8,
        case.nnei,
        case.n_node,
        True,
    )


def _descriptor_gradient(descriptor, case, seed=20261205):
    generator = torch.Generator(device=descriptor.device)
    generator.manual_seed(seed)
    return (
        torch.rand(descriptor.shape, device=descriptor.device, generator=generator)
        * 0.01
        * case.dgrad_scale
    )


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
@unittest.skipUnless(
    isinstance(
        getattr(torch.ops.deepmd, "dpa1_compress_tuning_table", None),
        torch._ops.OpOverloadPacket,
    ),
    "requires the P2.3 launch-tuning operators",
)
class TestRowSplit8P2b(unittest.TestCase):
    """The eight-warp row split (P2b.1)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.case = CanonicalCase(torch.device("cuda"))
        cls.reference_outputs = cls._evaluate_with_split(1)

    @classmethod
    def _evaluate_with_split(cls, row_split: int, threads: int | None = None):
        case = cls.case
        descriptor, _rotation, moment = _forward(case)
        dgrad = _descriptor_gradient(descriptor, case)
        _fold(case, dgrad, moment)
        torch.cuda.synchronize()
        table = list(torch.ops.deepmd.dpa1_compress_tuning_table(0))
        assert table, "launch-tuning cache is empty before first use"
        rewritten = list(table)
        for entry in range(int(table[13])):
            base = 14 + 15 * entry
            rewritten[base + 14] = row_split
            if threads is not None:
                rewritten[base + 13] = threads
        installed = int(torch.ops.deepmd.dpa1_compress_install_tuning_table(rewritten))
        assert installed == int(table[13]), "table install failed"
        try:
            descriptor, _rotation, moment = _forward(case)
            force, virial, atom_virial = _fold(case, dgrad, moment)
            outputs = (descriptor, moment, force, virial, atom_virial)
            descriptor, _rotation, moment = _forward(case)
            force, virial, atom_virial = _fold(case, dgrad, moment)
            repeat = (descriptor, moment, force, virial, atom_virial)
            for a, b in zip(outputs, repeat, strict=False):
                if a.numel():
                    assert torch.equal(a, b), (
                        "row-split outputs not bitwise reproducible"
                    )
            return outputs
        finally:
            torch.ops.deepmd.dpa1_compress_install_tuning_table(table)

    def test_row_split_8_matches_single_warp(self) -> None:
        reference = self.reference_outputs
        outputs = self._evaluate_with_split(8, threads=256)
        descriptor, moment, force, virial, atom_virial = outputs
        (
            descriptor_ref,
            moment_ref,
            force_ref,
            virial_ref,
            atom_virial_ref,
        ) = reference
        torch.cuda.synchronize()
        # The split changes only the summation grouping, exactly as the two-
        # and four-warp splits of P2.3.
        self.assertLess(
            (descriptor - descriptor_ref).abs().max().item(),
            1e-4 * descriptor_ref.abs().max().item(),
            "descriptor parity at row split 8",
        )
        self.assertLess(
            (moment - moment_ref).abs().max().item(),
            1e-4 * max(1.0, moment_ref.abs().max().item()),
            "moment parity at row split 8",
        )
        self.assertLess(
            (force - force_ref).abs().max().item(),
            2e-6,
            "force parity at row split 8",
        )
        self.assertLess(
            (virial - virial_ref).abs().max().item(),
            2e-5,
            "virial parity at row split 8",
        )
        self.assertLess(
            (atom_virial - atom_virial_ref).abs().max().item(),
            2e-5,
            "atom virial parity at row split 8",
        )

    def test_table_validates_eight_warp_entries(self) -> None:
        case = self.case
        descriptor, _rotation, moment = _forward(case)
        torch.cuda.synchronize()
        table = list(torch.ops.deepmd.dpa1_compress_tuning_table(0))
        assert table, "launch-tuning cache is empty"
        good = list(table)
        bad = list(table)
        for entry in range(int(table[13])):
            base = 14 + 15 * entry
            good[base + 13] = 256
            good[base + 14] = 8
            bad[base + 13] = 128
            bad[base + 14] = 8
        installed = int(torch.ops.deepmd.dpa1_compress_install_tuning_table(good))
        self.assertEqual(installed, int(table[13]))
        # An eight-warp entry that names a 128-thread block cannot serve its
        # row and must be skipped entry by entry.
        rejected = int(torch.ops.deepmd.dpa1_compress_install_tuning_table(bad))
        self.assertEqual(rejected, 0)
        try:
            # A validly installed eight-warp entry produces reproducible
            # outputs that match the single-warp reference.
            reference = self.reference_outputs
            dgrad = _descriptor_gradient(descriptor, case)
            _fold(case, dgrad, moment)
            descriptor8, _rotation, moment8 = _forward(case)
            force8, virial8, atom_virial8 = _fold(case, dgrad, moment8)
            self.assertLess(
                (descriptor8 - reference[0]).abs().max().item(),
                1e-4 * reference[0].abs().max().item(),
                "descriptor parity through the installed split-8 table",
            )
            self.assertLess(
                (force8 - reference[2]).abs().max().item(),
                2e-6,
                "force parity through the installed split-8 table",
            )
        finally:
            torch.ops.deepmd.dpa1_compress_install_tuning_table(table)


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestScanVariantsP2b(unittest.TestCase):
    """Folded / slotted gate loading (P2b.2).

    The variants leave the per-edge arithmetic untouched -- the gate value of
    an edge is read from a register copy of its type-pair row instead of a
    per-edge table lookup -- so every output bit of the pairwise path must
    survive. The variants are disabled through ``DP_COMPRESS_SCAN_VARIANTS=0``
    to compare the paths on one input.
    """

    @staticmethod
    def _evaluate(case) -> tuple[torch.Tensor, ...]:
        descriptor, _rotation, moment = _forward(case)
        dgrad = _descriptor_gradient(descriptor, case)
        force, virial, atom_virial = _fold(case, dgrad, moment)
        torch.cuda.synchronize()
        return (descriptor, moment, force, virial, atom_virial)

    @staticmethod
    def _with_variants(enabled: bool, case) -> tuple[torch.Tensor, ...]:
        saved = os.environ.get("DP_COMPRESS_SCAN_VARIANTS")
        try:
            os.environ["DP_COMPRESS_SCAN_VARIANTS"] = "1" if enabled else "0"
            return TestScanVariantsP2b._evaluate(case)
        finally:
            if saved is None:
                os.environ.pop("DP_COMPRESS_SCAN_VARIANTS", None)
            else:
                os.environ["DP_COMPRESS_SCAN_VARIANTS"] = saved

    def _assert_bits_preserved(self, case, what: str) -> None:
        pairwise = self._with_variants(False, case)
        variants = self._with_variants(True, case)
        for a, b in zip(pairwise, variants, strict=False):
            if a.numel():
                self.assertTrue(torch.equal(a, b), f"{what} changed the bits")
        # Repeat: deterministic run over run with the variants on.
        again = self._with_variants(True, case)
        for a, b in zip(variants, again, strict=False):
            if a.numel():
                self.assertTrue(torch.equal(a, b), f"{what} not reproducible")

    def test_slotted_four_types_preserve_the_pairwise_bits(self) -> None:
        # A four-type system walks the slotted-four scan; the typed case
        # sizes its gate table to the embedding's row count so every pair
        # index lands in the table.
        self._assert_bits_preserved(
            _typed_case(torch.device("cuda"), 4), "the slotted scan"
        )

    def test_folded_single_type_preserves_the_pairwise_bits(self) -> None:
        self._assert_bits_preserved(
            _typed_case(torch.device("cuda"), 1),
            "the folded single-type scan",
        )

    def test_wide_type_systems_fall_back_to_pairwise(self) -> None:
        self._assert_bits_preserved(
            _typed_case(torch.device("cuda"), 9),
            "the pairwise fallback of a wide type system",
        )


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestBondPrefetchP2b(unittest.TestCase):
    """L2 bond prefetch (P2b.3): a cache hint cannot change a result.

    ``DP_COMPRESS_PREFETCH_BONDS`` forces the auto rule (edge storage above
    the device's L2) on and off so both paths run on one small input.
    """

    @staticmethod
    def _evaluate(case) -> tuple[torch.Tensor, ...]:
        descriptor, _rotation, moment = _forward(case)
        dgrad = _descriptor_gradient(descriptor, case)
        force, virial, atom_virial = _fold(case, dgrad, moment)
        torch.cuda.synchronize()
        return (descriptor, moment, force, virial, atom_virial)

    def test_prefetch_leaves_the_outputs_unchanged(self) -> None:
        case = _typed_case(torch.device("cuda"), 4)
        saved = os.environ.get("DP_COMPRESS_PREFETCH_BONDS")
        try:
            os.environ["DP_COMPRESS_PREFETCH_BONDS"] = "0"
            without = self._evaluate(case)
            os.environ["DP_COMPRESS_PREFETCH_BONDS"] = "1"
            with_prefetch = self._evaluate(case)
            for a, b in zip(without, with_prefetch, strict=False):
                if a.numel():
                    self.assertTrue(
                        torch.equal(a, b),
                        "the bond prefetch changed the operator bits",
                    )
        finally:
            if saved is None:
                os.environ.pop("DP_COMPRESS_PREFETCH_BONDS", None)
            else:
                os.environ["DP_COMPRESS_PREFETCH_BONDS"] = saved


class TestLowRankReport(unittest.TestCase):
    def test_freeze_report_after_disabled_call(self) -> None:
        from deepmd.kernels.cuda.dpa1 import canonical

        desc = SimpleNamespace(compress_data=[torch.ones(4, 12, device="cpu")])
        key = "DP_COMPRESS_LOW_RANK_REPORT"
        with (
            patch.object(canonical, "_low_rank_reported", False),
            patch.dict(os.environ, {key: "0"}),
        ):
            with self.assertNoLogs(canonical.__name__, level="INFO"):
                canonical._low_rank_freeze_report(desc)
            os.environ[key] = "1"
            with self.assertLogs(canonical.__name__, level="INFO") as captured:
                canonical._low_rank_freeze_report(desc)
                canonical._low_rank_freeze_report(desc)
            self.assertEqual(len(captured.records), 1)
            self.assertIn("direct_bytes", captured.records[0].getMessage())


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestLowRankP2b(unittest.TestCase):
    """The SVD low-rank radial analysis of P2b.5 (python side).

    A rank-exact table passes the 1e-8 criterion and a random full-rank one
    fails it; the low-rank artifacts reproduce the knot values and slopes of
    the channels they replace through the expansion. The rank-exact cases
    stay in fp64 because the criterion sits below the rounding of the fp32
    storage: an already-rounded table cannot certify its own basis, which is
    the honest (conservative) answer the analysis gives for such data.
    """

    WIDTH = 64
    SEGMENTS = 400

    @staticmethod
    def _quintic(values: torch.Tensor, slopes: torch.Tensor) -> torch.Tensor:
        """Quartic+pair segments of Hermite data (S, 6W): c0, c1 from the
        knots, the inner coefficients zero (the analysis reads only c0 / c1
        and the artifacts project all six linely, so any fill serves).
        """
        zeros = torch.zeros_like(values, device="cpu")
        stack = torch.stack([values, slopes, zeros, zeros, zeros, zeros], dim=-1)
        return stack.reshape(values.shape[0], -1)

    def test_rank_exact_table_is_adopted(self) -> None:
        generator = torch.Generator(device="cpu").manual_seed(20261206)
        profiles = torch.randn(
            self.SEGMENTS, 8, dtype=torch.float64, device="cpu", generator=generator
        )
        mixing = torch.randn(
            8, self.WIDTH, dtype=torch.float64, device="cpu", generator=generator
        )
        values = (profiles @ mixing) / 8.0
        slope_profiles = torch.randn(
            self.SEGMENTS, 8, dtype=torch.float64, device="cpu", generator=generator
        )
        slopes = (slope_profiles @ mixing) / 100.0
        table = self._quintic(values, slopes)
        from deepmd.kernels.cuda.dpa1.graph_compress import (
            low_rank_radial_analysis,
        )

        report = low_rank_radial_analysis(table, basis=16)
        self.assertEqual(report["width"], self.WIDTH)
        self.assertLess(report["value_error"], 1e-8, "value criterion")
        self.assertLess(report["slope_error"], 1e-8, "slope criterion")
        self.assertTrue(report["adopted"])

    def test_random_table_is_rejected(self) -> None:
        generator = torch.Generator(device="cpu").manual_seed(20261207)
        values = torch.randn(
            self.SEGMENTS,
            self.WIDTH,
            dtype=torch.float64,
            device="cpu",
            generator=generator,
        )
        slopes = torch.randn_like(values, device="cpu") / 100.0
        table = self._quintic(values, slopes)
        from deepmd.kernels.cuda.dpa1.graph_compress import (
            low_rank_radial_analysis,
        )

        report = low_rank_radial_analysis(table, basis=16)
        self.assertFalse(report["adopted"])
        self.assertGreater(report["value_error"], 1e-8, "a random table cannot pass")

    def test_low_rank_table_reproduces_the_knots(self) -> None:
        generator = torch.Generator(device="cpu").manual_seed(20261208)
        profiles = torch.randn(
            self.SEGMENTS, 6, dtype=torch.float64, device="cpu", generator=generator
        )
        mixing = torch.randn(
            6, self.WIDTH, dtype=torch.float64, device="cpu", generator=generator
        )
        values = (profiles @ mixing) / 6.0
        slope_profiles = torch.randn(
            self.SEGMENTS, 6, dtype=torch.float64, device="cpu", generator=generator
        )
        slopes = (slope_profiles @ mixing) / 50.0
        table = self._quintic(values, slopes)
        from deepmd.kernels.cuda.dpa1.graph_compress import (
            _radial_knot_data,
            low_rank_radial_table,
        )

        basis_table, expansion = low_rank_radial_table(table, basis=6)
        basis_values, basis_slopes = _radial_knot_data(basis_table)
        recovered_values = basis_values @ expansion.to(torch.float64)
        recovered_slopes = basis_slopes @ expansion.to(torch.float64)
        reference_values, reference_slopes = _radial_knot_data(table)
        self.assertLess(
            (recovered_values - reference_values).abs().max().item(),
            1e-5 * reference_values.abs().max().item(),
            "knot values through the low-rank artifacts",
        )
        self.assertLess(
            (recovered_slopes - reference_slopes).abs().max().item(),
            1e-5 * max(1.0, reference_slopes.abs().max().item()),
            "knot slopes through the low-rank artifacts",
        )


def _typed_case(device: torch.device, ntypes: int) -> CanonicalCase:
    """CanonicalCase of ``ntypes`` types (its lattice with ``idx % ntypes``)."""
    import numpy as np

    case = CanonicalCase.__new__(CanonicalCase)
    torch.manual_seed(20261201)
    rng = np.random.default_rng(20261201)
    case.device = device
    case.ntypes = ntypes
    case.width = 32
    case.axis = 4
    case.rcut = 6.0
    case.rcut_smooth = 0.5
    case.lower = 0.5
    case.upper = 5.5
    case.stride0 = 0.002
    case.stride1 = 0.025
    case.table_max = 6.5
    case.nnei = 120.0

    n_side = 5
    positions = []
    types = []
    idx = 0
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                positions.append(np.array([ix, iy, iz], dtype=np.float64) * 1.9)
                types.append(idx % ntypes)
                idx += 1
    pos = np.array(positions)
    pos += rng.uniform(-0.05, 0.05, pos.shape)
    case.natoms = len(pos)

    src_list = []
    dst_list = []
    vec_list = []
    for dst in range(case.natoms):
        for src in range(case.natoms):
            if src == dst:
                continue
            vec = pos[src] - pos[dst]
            if np.linalg.norm(vec) < case.rcut:
                src_list.append(src)
                dst_list.append(dst)
                vec_list.append(vec)
    case.nedges = len(src_list)
    storage = max(case.nedges, 2)

    order = np.argsort(dst_list, kind="stable")
    src_sorted = np.array(src_list)[order]
    vec_sorted = np.array(vec_list)[order]
    row_counts = np.bincount(np.array(dst_list)[order], minlength=case.natoms).astype(
        np.int64
    )
    case.destination_row_ptr = torch.tensor(
        np.concatenate([[0], np.cumsum(row_counts)]),
        dtype=torch.int64,
        device=device,
    )
    case.source = torch.zeros(storage, dtype=torch.uint32, device=device)
    case.source[: case.nedges] = torch.tensor(src_sorted, device=device).to(
        torch.uint32
    )
    case.edge_vec = torch.zeros(storage, 3, dtype=torch.float32, device=device)
    case.edge_vec[: case.nedges] = torch.tensor(
        vec_sorted, dtype=torch.float32, device=device
    )
    case.atype = torch.tensor(types, dtype=torch.int64, device=device)
    case.n_node = torch.tensor([case.natoms], dtype=torch.int64, device=device)

    segments = (
        int((case.upper - case.lower) / case.stride0)
        + int((case.table_max - case.upper) / case.stride1)
        + 2
    )
    table = rng.uniform(-0.02, 0.02, (segments, case.width * 6))
    case.table = torch.tensor(table, dtype=torch.float32, device=device)
    # The operator derives the type count from the type embedding's row count
    # (ntypes + 1 here, the padding row included), so the pair index runs to
    # (ntypes + 1)^2 - 1: the gate table must cover that span or its last
    # types read past the end (allocation garbage, stable within a process
    # but not across them).
    case.gate_table = torch.tensor(
        rng.uniform(-0.5, 0.5, ((case.ntypes + 1) * (case.ntypes + 1), case.width)),
        dtype=torch.float32,
        device=device,
    )
    case.type_embedding = torch.randn(case.ntypes + 1, 8, device=device) * 0.1
    case.mean = torch.zeros(case.ntypes + 1, 4, device=device)
    case.inverse_stddev = torch.ones(case.ntypes + 1, 4, device=device)
    case.degree_gain = torch.empty(0, device=device)
    case.dgrad_scale = 2.0e6
    return case


if __name__ == "__main__":
    unittest.main()
