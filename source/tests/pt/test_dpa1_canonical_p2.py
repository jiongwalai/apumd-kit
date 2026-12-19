# SPDX-License-Identifier: LGPL-3.0-or-later
"""P2 canonical DPA1 fitting-stack tests (SIMT GEMM + fused panel + routes).

Builds small synthetic fitting networks and checks, entirely at the
torch.ops level (no model artifacts needed):

* the per-layer SIMT GEMM operators (``graph_fitting`` /
  ``graph_fitting_backward``) reproduce a torch matmul reference at the fp32
  level, deterministically (repeated runs are bitwise equal);
* ``graph_fitting_energy_gradient`` and its route-selecting twin agree
  bitwise for an empty table, and every route the dispatch compares (the
  rules, the per-layer kernels and each fused shape that runs on this
  device) returns the bits of the rules;
* the freeze-time route queries answer consistently: the fingerprint has the
  documented length, the run-size bands are increasing, and resolving under
  a foreign or malformed table falls back to the rules;
* the single fused canonical operator (``dpa1_canonical_energy_force``)
  produces bitwise-equal force and virial whatever fitting route its table
  names, and tiling stays equivalent.
"""

import unittest

import torch

from .test_dpa1_canonical_p1 import (
    CanonicalCase,
    _load_ops,
)
import itertools

PER_LAYER = -1
RULES = 0


class FittingCase:
    """One square fitting network over a random descriptor."""

    def __init__(self, device: torch.device, width: int, layers: int) -> None:
        torch.manual_seed(20261202)
        self.device = device
        self.width = width
        self.nodes = 4096
        self.ntypes = 4
        self.x = torch.randn(self.nodes, width, device=device) * 0.5
        self.ws = [
            torch.randn(width, width, device=device) * (0.5 / width**0.5)
            for _ in range(layers)
        ]
        self.bs = [torch.zeros(width, device=device) for _ in range(layers)]
        # Identity residuals on the square layers exercise both epilogues.
        self.resnets = [1] * layers
        self.w_head = torch.randn(width, device=device) * 0.1
        self.b_head = torch.zeros(1, device=device)
        self.bias_atom_e = torch.randn(self.ntypes, dtype=torch.float64, device=device)
        self.atype = torch.randint(0, self.ntypes, (self.nodes,), device=device)
        self.seed = torch.ones(self.nodes, dtype=torch.float64, device=device)

    def reference(self, act: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """fp32 torch reference of the energy and the input cotangent."""

        def activate(pre: torch.Tensor) -> torch.Tensor:
            if act == 0:
                return torch.tanh(pre)
            if act == 2:
                a = torch.clamp(torch.abs(pre), max=2.0)
                return torch.sign(pre) * (a - 0.25 * a**3 + 0.0625 * a**4)
            return torch.nn.functional.silu(pre)

        def activation_derivative(pre: torch.Tensor) -> torch.Tensor:
            if act == 0:
                return 1.0 - torch.tanh(pre) ** 2
            if act == 2:
                a = torch.abs(pre)
                return torch.where(
                    a >= 2.0,
                    torch.zeros_like(a),
                    1.0 - 0.75 * a**2 + 0.25 * a**3,
                )
            sigmoid = torch.sigmoid(pre)
            return sigmoid * (1.0 + pre * (1.0 - sigmoid))

        cur = self.x.clone()
        pres = []
        for w, b in zip(self.ws, self.bs, strict=True):
            pre = cur @ w
            pres.append(pre)
            cur = activate(pre + b) + cur
        e = (cur @ self.w_head).to(torch.float64) + self.bias_atom_e[self.atype]
        dh = self.seed.to(torch.float32).reshape(-1, 1) * self.w_head
        for layer in range(len(self.ws) - 1, -1, -1):
            slope = activation_derivative(pres[layer] + self.bs[layer])
            dx = (dh * slope) @ self.ws[layer].t() + dh
            dh = dx
        return e.reshape(-1, 1), dh

    def forced_table(self, choice: int) -> list[int]:
        if choice == RULES:
            return []
        fingerprint = torch.ops.deepmd.graph_fitting_energy_gradient_route_fingerprint(
            self.x.get_device()
        )
        return [0x52545431, *fingerprint, 1, choice]


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestSimtFittingP2(unittest.TestCase):
    """Per-layer SIMT GEMMs: parity and determinism."""

    def test_forward_backward_parity(self) -> None:
        case = FittingCase(torch.device("cuda"), width=128, layers=3)
        e, saved = torch.ops.deepmd.graph_fitting(
            case.x,
            case.atype,
            case.ws,
            case.bs,
            case.resnets,
            case.w_head,
            case.b_head,
            case.bias_atom_e,
            0,
        )
        d_x = torch.ops.deepmd.graph_fitting_backward(
            case.seed.reshape(-1, 1),
            saved,
            case.ws,
            case.bs,
            case.resnets,
            case.w_head,
            0,
        )
        e_ref, d_x_ref = case.reference()
        torch.cuda.synchronize()
        # Both sides are fp32 roundings of the same arithmetic.
        self.assertLess((e - e_ref).abs().max().item(), 5e-5, "energy parity vs torch")
        self.assertLess(
            (d_x - d_x_ref).abs().max().item(),
            5e-4 * d_x_ref.abs().max().item(),
            "cotangent parity vs torch",
        )

    def test_forward_is_deterministic(self) -> None:
        case = FittingCase(torch.device("cuda"), width=128, layers=3)
        e_a, saved_a = torch.ops.deepmd.graph_fitting(
            case.x,
            case.atype,
            case.ws,
            case.bs,
            case.resnets,
            case.w_head,
            case.b_head,
            case.bias_atom_e,
            0,
        )
        e_b, saved_b = torch.ops.deepmd.graph_fitting(
            case.x,
            case.atype,
            case.ws,
            case.bs,
            case.resnets,
            case.w_head,
            case.b_head,
            case.bias_atom_e,
            0,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(e_a, e_b))
        self.assertTrue(torch.equal(saved_a, saved_b))

    def test_tanh4_forward_backward_parity(self) -> None:
        case = FittingCase(torch.device("cuda"), width=128, layers=3)
        energy, saved = torch.ops.deepmd.graph_fitting(
            case.x,
            case.atype,
            case.ws,
            case.bs,
            case.resnets,
            case.w_head,
            case.b_head,
            case.bias_atom_e,
            2,
        )
        cotangent = torch.ops.deepmd.graph_fitting_backward(
            case.seed.reshape(-1, 1),
            saved,
            case.ws,
            case.bs,
            case.resnets,
            case.w_head,
            2,
        )
        energy_ref, cotangent_ref = case.reference(2)
        torch.cuda.synchronize()
        torch.testing.assert_close(energy, energy_ref, atol=5e-5, rtol=5e-6)
        torch.testing.assert_close(
            cotangent,
            cotangent_ref,
            atol=5e-4 * cotangent_ref.abs().max(),
            rtol=5e-5,
        )


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
@unittest.skipUnless(
    isinstance(
        getattr(torch.ops.deepmd, "graph_fitting_energy_gradient_route", None),
        torch._ops.OpOverloadPacket,
    ),
    "requires the P2 route operators",
)
class TestFittingRoutesP2(unittest.TestCase):
    """Fused panel routes: bitwise agreement with the rules."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.case = FittingCase(torch.device("cuda"), width=128, layers=3)

    def _run(self, table: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        case = self.case
        x = case.x.clone()
        e = torch.ops.deepmd.graph_fitting_energy_gradient_route(
            x,
            case.atype,
            case.ws,
            case.bs,
            case.resnets,
            case.w_head,
            case.b_head,
            case.bias_atom_e,
            0,
            case.seed,
            0,
            table,
        )
        return e, x

    def test_empty_table_matches_the_plain_operator(self) -> None:
        case = self.case
        x_plain = case.x.clone()
        e_plain = torch.ops.deepmd.graph_fitting_energy_gradient(
            x_plain,
            case.atype,
            case.ws,
            case.bs,
            case.resnets,
            case.w_head,
            case.b_head,
            case.bias_atom_e,
            0,
            case.seed,
            0,
        )
        e_route, x_route = self._run([])
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(e_plain, e_route))
        self.assertTrue(torch.equal(x_plain, x_route))

    def test_every_route_returns_the_bits_of_the_rules(self) -> None:
        case = self.case
        device = case.x.get_device()
        e_rules, d_x_rules = self._run([])
        torch.cuda.synchronize()
        width = case.ws[0].shape[1]
        nodes = case.nodes
        routes = [
            int(key)
            for key in torch.ops.deepmd.graph_fitting_energy_gradient_route_choices(
                device, width, nodes
            )
        ]
        rule = int(
            torch.ops.deepmd.graph_fitting_energy_gradient_route_rule(case.ws, nodes)
        )
        candidates = sorted({rule, PER_LAYER, *routes})
        checked = 0
        for route in candidates:
            resolved = int(
                torch.ops.deepmd.graph_fitting_energy_gradient_route_resolve(
                    case.ws, nodes, self._candidate_table(route)
                )
            )
            if resolved in (RULES, route):
                e, d_x = self._run(self._candidate_table(route))
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.equal(e, e_rules),
                    f"route {route} changed the energy bits",
                )
                self.assertTrue(
                    torch.equal(d_x, d_x_rules),
                    f"route {route} changed the cotangent bits",
                )
                checked += 1
        # The rules route always resolves, and so does every route that the
        # queries of the twin list for the run: each was bitwise-checked
        # against the rules above.
        self.assertGreaterEqual(checked, 1 + len(set(routes) - {rule}))

    def _candidate_table(self, route: int) -> list[int]:
        return self.case.forced_table(route)

    def test_route_queries_are_consistent(self) -> None:
        case = self.case
        device = case.x.get_device()
        width = int(case.ws[0].shape[1])
        din = int(case.ws[0].shape[0])
        # int[] operators answer with plain python lists.
        fingerprint = list(
            torch.ops.deepmd.graph_fitting_energy_gradient_route_fingerprint(device)
        )
        self.assertEqual(len(fingerprint), 11)
        bands = list(
            torch.ops.deepmd.graph_fitting_energy_gradient_route_bands(
                device, width, din, 65536
            )
        )
        self.assertTrue(
            all(a < b for a, b in itertools.pairwise(bands)),
            "bands must increase",
        )
        # A foreign table (wrong magic) leaves the run to the rules.
        foreign = [0xDEADBEEF, *fingerprint, 1, 12345]
        self.assertEqual(
            int(
                torch.ops.deepmd.graph_fitting_energy_gradient_route_resolve(
                    case.ws, case.nodes, foreign
                )
            ),
            int(
                torch.ops.deepmd.graph_fitting_energy_gradient_route_rule(
                    case.ws, case.nodes
                )
            ),
        )


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
@unittest.skipUnless(
    isinstance(
        getattr(torch.ops.deepmd, "dpa1_compress_tuning_table", None),
        torch._ops.OpOverloadPacket,
    ),
    "requires the P2.3 launch-tuning operators",
)
class TestRowSplitP2(unittest.TestCase):
    """Row-split scan variants (P2.3): parity and determinism.

    The launch-tuning table is dumped after a first use, its row-split
    field rewritten to each variant and reinstalled, and the forward and
    fold outputs of every variant compared with the single-warp reference:
    the split merges are a fixed reorder of the same sums, so the moments
    agree at the fp32 level and the folded force words at the fixed-point
    level (run-to-run deterministic per configuration).
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.case = CanonicalCase(torch.device("cuda"))
        # One round of forward + fold populates the tuning cache of this
        # process for every key this case uses.
        cls.reference_outputs = cls._evaluate_with_split(1)

    @staticmethod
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

    @staticmethod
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

    @classmethod
    def _evaluate_with_split(cls, row_split: int):
        case = cls.case
        # One forward pass and fold with the process's own tuning (the
        # runtime scan runs on first use) so the cache holds entries for the
        # keys of this case.
        descriptor, _rotation, moment = cls._forward(case)
        generator = torch.Generator(device=descriptor.device)
        generator.manual_seed(20261203)
        dgrad = (
            torch.rand(descriptor.shape, device=descriptor.device, generator=generator)
            * 0.01
            * case.dgrad_scale
        )
        cls._fold(case, dgrad, moment)
        torch.cuda.synchronize()
        table = list(torch.ops.deepmd.dpa1_compress_tuning_table(0))
        assert table, "launch-tuning cache is empty before first use"
        rewritten = list(table)
        for entry in range(int(table[13])):
            rewritten[14 + 15 * entry + 14] = row_split
        installed = int(torch.ops.deepmd.dpa1_compress_install_tuning_table(rewritten))
        assert installed == int(table[13]), "table install failed"
        try:
            descriptor, _rotation, moment = cls._forward(case)
            force, virial, atom_virial = cls._fold(case, dgrad, moment)
            outputs = (descriptor, moment, force, virial, atom_virial)
            # Repeat: a configuration's outputs are reproducible run to run.
            descriptor, _rotation, moment = cls._forward(case)
            force, virial, atom_virial = cls._fold(case, dgrad, moment)
            repeat = (descriptor, moment, force, virial, atom_virial)
            for a, b in zip(outputs, repeat, strict=False):
                if a.numel():
                    assert torch.equal(a, b), (
                        "row-split outputs not bitwise reproducible"
                    )
            return outputs
        finally:
            torch.ops.deepmd.dpa1_compress_install_tuning_table(table)

    def test_row_split_matches_single_warp(self) -> None:
        reference = self.reference_outputs
        for row_split in (2, 4):
            outputs = self._evaluate_with_split(row_split)
            descriptor, moment, force, virial, atom_virial = outputs
            (
                descriptor_ref,
                moment_ref,
                force_ref,
                virial_ref,
                atom_virial_ref,
            ) = reference
            torch.cuda.synchronize()
            # The split changes only the summation grouping: the fp32 moments
            # stay within rounding of the single-warp sums and the folded
            # force within the fixed-point resolution.
            self.assertLess(
                (descriptor - descriptor_ref).abs().max().item(),
                1e-4 * descriptor_ref.abs().max().item(),
                f"descriptor parity at row split {row_split}",
            )
            self.assertLess(
                (moment - moment_ref).abs().max().item(),
                1e-4 * max(1.0, moment_ref.abs().max().item()),
                f"moment parity at row split {row_split}",
            )
            self.assertLess(
                (force - force_ref).abs().max().item(),
                2e-6,
                f"force parity at row split {row_split}",
            )
            self.assertLess(
                (virial - virial_ref).abs().max().item(),
                2e-5,
                f"virial parity at row split {row_split}",
            )
            self.assertLess(
                (atom_virial - atom_virial_ref).abs().max().item(),
                2e-5,
                f"atom virial parity at row split {row_split}",
            )


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
@unittest.skipUnless(
    isinstance(
        getattr(torch.ops.deepmd, "dpa1_canonical_energy_force", None),
        torch._ops.OpOverloadPacket,
    ),
    "requires the single fused operator",
)
class TestCanonicalSingleOpRoutesP2(unittest.TestCase):
    """The single canonical operator under forced fitting routes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.case = CanonicalCase(torch.device("cuda"))
        descriptor, moment = cls.case.descriptor_and_moment()
        cls.case.moment = moment
        width_in = descriptor.shape[1]
        # A square network of a width the fused panel is compiled for.
        cls.ws = [
            torch.randn(width_in, width_in, device=descriptor.device) * 0.03
            for _ in range(3)
        ]
        cls.bs = [torch.zeros(width_in, device=descriptor.device) for _ in range(3)]
        cls.resnets = [0, 0, 0]
        cls.w_head = torch.randn(width_in, device=descriptor.device) * 0.03
        cls.b_head = torch.zeros(1, device=descriptor.device)
        cls.bias_atom_e = torch.randn(
            cls.case.ntypes + 1, dtype=torch.float64, device=descriptor.device
        )
        cls.seed = torch.ones(
            cls.case.natoms, dtype=torch.float64, device=descriptor.device
        )

    def _single(self, route_table: list[int]):
        case = self.case
        return torch.ops.deepmd.dpa1_canonical_energy_force(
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
            0,  # type_one_side
            0,  # concatenate_type_embedding
            1,  # smooth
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
            4,  # basis_dim
            self.ws,
            self.bs,
            self.resnets,
            self.w_head,
            self.b_head,
            self.bias_atom_e,
            0,  # tanh
            self.seed,
            case.n_node,
            0,  # one run
            True,
            route_table,
        )

    def test_routes_do_not_change_the_force_bits(self) -> None:
        outputs_rules = self._single([])
        fingerprint = torch.ops.deepmd.graph_fitting_energy_gradient_route_fingerprint(
            self.case.edge_vec.get_device()
        )
        width = int(self.ws[0].shape[1])
        nodes = self.case.natoms
        routes = [
            int(key)
            for key in torch.ops.deepmd.graph_fitting_energy_gradient_route_choices(
                self.case.edge_vec.get_device(), width, nodes
            )
        ]
        checked = 0
        for route in sorted({PER_LAYER, *routes}):
            table = [0x52545431, *fingerprint, 1, route]
            outputs = self._single(table)
            torch.cuda.synchronize()
            for a, b in zip(outputs, outputs_rules, strict=False):
                if a.numel():
                    self.assertTrue(
                        torch.equal(a, b),
                        f"fitting route {route} changed the operator bits",
                    )
            checked += 1
        self.assertGreaterEqual(checked, 1)


if __name__ == "__main__":
    unittest.main()
