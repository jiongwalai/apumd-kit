# SPDX-License-Identifier: LGPL-3.0-or-later
"""S4 canonical DPA1 small-system panel tests.

The runs a LAMMPS step of a small system evaluates -- hundreds to a few
thousand nodes -- leave most of the device idle under the 32-node panels of
the fused fitting network, and the per-layer kernels that serve them instead
on a device of compute capability 7.x pay a whole weight stream per kernel.
S4 adds two families of fused shapes for such runs and checks them here,
entirely at the torch.ops level:

* panels of 8 and 16 nodes, which put two to four times the CTAs of a
  32-node panel on the device;
* soft column splits, whose two or four CTAs per panel synchronize through
  counting barriers in global memory on devices without hardware clusters
  (below compute capability 9.0) and exchange their column slices through
  L2 -- they serve only a run whose every CTA stays resident at once, which
  the route queries answer consistently.

Every one of these shapes, and the register-staged weight stream that S4
also gives every fused shape of an image below compute capability 8.0,
evaluates the same contractions in the same order as the rules: the energy
and the input cotangent of every route must equal the bits of the rules, at
the run sizes the shapes serve and over repeated runs, which also stresses
the barrier protocol of a soft split against races.
"""

from typing import ClassVar

import unittest

import torch

from .test_dpa1_canonical_p1 import (
    _load_ops,
)
import itertools

PER_LAYER = -1
RULES = 0


class SmallSystemCase:
    """The fitting network of the deployment over runs of few nodes.

    The network is that of the deployment, ``din -> width -> width -> width``
    with identity residuals on the square layers only, at the hidden width of
    the deployment by default.
    """

    def __init__(self, device: torch.device, nodes: int, width: int = 128) -> None:
        torch.manual_seed(20261202 + nodes + width)
        self.device = device
        self.nodes = nodes
        self.ntypes = 4
        self.din = 136
        self.width = width
        self.x = torch.randn(nodes, self.din, device=device) * 0.5
        self.ws = [
            torch.randn(
                self.din if layer == 0 else self.width, self.width, device=device
            )
            * (0.5 / self.width**0.5)
            for layer in range(3)
        ]
        self.bs = [torch.zeros(self.width, device=device) for _ in range(3)]
        self.resnets = [0, 1, 1]
        self.w_head = torch.randn(self.width, device=device) * 0.1
        self.b_head = torch.zeros(1, device=device)
        self.bias_atom_e = torch.randn(self.ntypes, dtype=torch.float64, device=device)
        self.atype = torch.randint(0, self.ntypes, (nodes,), device=device)
        self.seed = torch.ones(nodes, dtype=torch.float64, device=device)

    def run(self, route_table: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.x.clone()
        e = torch.ops.deepmd.graph_fitting_energy_gradient_route(
            x,
            self.atype,
            self.ws,
            self.bs,
            self.resnets,
            self.w_head,
            self.b_head,
            self.bias_atom_e,
            0,
            self.seed,
            0,
            route_table,
        )
        return e, x

    def forced_table(self, choice: int) -> list[int]:
        if choice == RULES:
            return []
        fingerprint = torch.ops.deepmd.graph_fitting_energy_gradient_route_fingerprint(
            self.x.get_device()
        )
        return [0x52545431, *fingerprint, 1, choice]


def _routes(device: int, width: int, nodes: int) -> list[int]:
    """The routes that the queries of the twin compare on a run.

    They answer for the fused shapes of the kernels_cuda library, which the
    twin and the fused energy-force operator of DPA1 run; the route query
    operators of the production library answer for the shapes of that one.
    """
    choices = torch.ops.deepmd.graph_fitting_energy_gradient_route_choices(
        device, width, nodes
    )
    return [int(key) for key in choices]


def _soft_choices(case: SmallSystemCase) -> list[int]:
    """The compared routes of the case's run that split a panel softly."""
    keys = _routes(case.x.get_device(), case.ws[0].shape[1], case.nodes)
    return [key for key in keys if key >> 62 & 1]


def _panel_rows(key: int) -> int:
    """Nodes of a panel of a route key: four rows per thread row and warp row."""
    return 4 * ((key >> 15) & 63) * ((key >> 27) & 63)


def _small_panels(device: int, width: int, nodes: int) -> list[int]:
    """The routes of a run that take a panel of fewer than 32 nodes on one CTA."""
    return [
        key
        for key in _routes(device, width, nodes)
        if (key >> 9) & 63 == 1 and not key >> 62 & 1 and _panel_rows(key) < 32
    ]


def _panel_bytes(width: int, rows: int) -> int:
    """Shared memory of a panel of one CTA, eight slices of eight rows deep."""
    return 4 * (width * (rows + 4) + 8 * 8 * (width + 4) + 2 * 8 * (rows + 4))


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
@unittest.skipUnless(
    isinstance(
        getattr(torch.ops.deepmd, "graph_fitting_energy_gradient_route", None),
        torch._ops.OpOverloadPacket,
    ),
    "requires the P2 route operators",
)
class TestSmallSystemPanelsS4(unittest.TestCase):
    """Panels and column splits of small runs: bits, races and routing."""

    NODES: ClassVar[list[int]] = [1, 33, 207, 621, 1200, 2560]

    def test_every_route_keeps_the_bits_of_the_rules(self) -> None:
        for nodes in self.NODES:
            with self.subTest(nodes=nodes):
                case = SmallSystemCase(torch.device("cuda"), nodes)
                e_rules, x_rules = case.run([])
                routes = _routes(case.x.get_device(), case.width, nodes)
                rule = int(
                    torch.ops.deepmd.graph_fitting_energy_gradient_route_rule(
                        case.ws, nodes
                    )
                )
                self.assertIn(rule, {*routes, PER_LAYER})
                for route in sorted({rule, PER_LAYER, *routes}):
                    resolved = int(
                        torch.ops.deepmd.graph_fitting_energy_gradient_route_resolve(
                            case.ws, nodes, case.forced_table(route)
                        )
                    )
                    self.assertIn(resolved, (RULES, route))
                    e, x = case.run(case.forced_table(route))
                    self.assertTrue(
                        torch.equal(e, e_rules),
                        f"route {route} changed the energy bits at {nodes} nodes",
                    )
                    self.assertTrue(
                        torch.equal(x, x_rules),
                        f"route {route} changed the cotangent bits at {nodes} nodes",
                    )

    def test_the_queries_answer_for_the_shapes_of_the_twin(self) -> None:
        """The queries list the small panels of width 128 among the routes."""
        device = torch.cuda.current_device()
        routes = _routes(device, 128, 207)
        self.assertTrue(routes, "no fused shape of width 128 runs at 207 nodes")
        self.assertTrue(all(key & 511 == 128 for key in routes))
        panels = {
            4 * ((key >> 15) & 63) * ((key >> 27) & 63)
            for key in routes
            if (key >> 9) & 63 == 1 and not key >> 62 & 1
        }
        self.assertTrue({8, 16} <= panels, f"panels {sorted(panels)}")

    def test_every_compiled_width_carries_small_panels(self) -> None:
        """Each compiled width lists panels of 8 and 16 nodes for a small run.

        SmallPanels<W> of graph_fitting.cu is the set of width 128 with the
        width substituted, so a freeze-time measurement finds small panels at
        every width at which it finds fused shapes: a panel whose shared
        memory the device admits is among the routes.
        """
        device = torch.cuda.current_device()
        optin = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
        for width in (64, 96, 128, 192, 256):
            with self.subTest(width=width):
                panels = {
                    4 * ((key >> 15) & 63) * ((key >> 27) & 63)
                    for key in _routes(device, width, 207)
                    if (key >> 9) & 63 == 1 and not key >> 62 & 1
                }
                admitted = {
                    rows for rows in (8, 16) if _panel_bytes(width, rows) <= optin
                }
                self.assertTrue(admitted, "the device admits no small panel")
                self.assertTrue(
                    admitted <= panels, f"panels {sorted(panels)} at width {width}"
                )

    def test_small_panels_of_every_width_keep_the_bits_of_the_rules(self) -> None:
        """The small panels that the width substituted return the rules' bits.

        Every route of a run of 33, 207 or 621 nodes that takes a panel of 8
        or 16 nodes, at each compiled width other than 128 (whose routes the
        test above covers), gives the energy and the input cotangent of the
        rules bit for bit.
        """
        device = torch.device("cuda")
        checked = 0
        for width in (64, 96, 192, 256):
            for nodes in (33, 207, 621):
                case = SmallSystemCase(device, nodes, width)
                e_rules, x_rules = case.run([])
                for route in _small_panels(case.x.get_device(), width, nodes):
                    with self.subTest(width=width, nodes=nodes, route=route):
                        resolved = int(
                            torch.ops.deepmd.graph_fitting_energy_gradient_route_resolve(
                                case.ws, nodes, case.forced_table(route)
                            )
                        )
                        self.assertEqual(resolved, route)
                        e, x = case.run(case.forced_table(route))
                        self.assertTrue(torch.equal(e, e_rules))
                        self.assertTrue(torch.equal(x, x_rules))
                        checked += 1
        self.assertGreater(checked, 0)

    def test_soft_splits_do_not_race(self) -> None:
        """Repeated soft-split runs keep the bits of one steady pass.

        The panels of a soft split synchronize through global memory; a run
        whose barrier ordering were racy would flip bits between runs.
        """
        for nodes in (207, 621):
            with self.subTest(nodes=nodes):
                case = SmallSystemCase(torch.device("cuda"), nodes)
                soft = _soft_choices(case)
                if not soft:
                    self.skipTest("no soft column split runs at this size")
                e_ref, x_ref = case.run([])
                for _ in range(64):
                    for route in soft:
                        e, x = case.run(case.forced_table(route))
                        self.assertTrue(torch.equal(e, e_ref))
                        self.assertTrue(torch.equal(x, x_ref))

    def test_soft_splits_leave_runs_beyond_one_wave(self) -> None:
        """A run whose panels outgrow co-residency falls back to the rules."""
        case = SmallSystemCase(torch.device("cuda"), 207)
        soft = _soft_choices(case)
        if not soft:
            self.skipTest("no soft column split runs on this device")
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        # Every soft split serves at most one wave of its CTAs; a run of
        # more nodes than any wave of the smallest split holds cannot take
        # one, whatever the table says.
        huge = 32 * (sms + 1) * 4
        beyond = SmallSystemCase(torch.device("cuda"), huge)
        for route in soft:
            resolved = int(
                torch.ops.deepmd.graph_fitting_energy_gradient_route_resolve(
                    beyond.ws, huge, beyond.forced_table(route)
                )
            )
            self.assertNotEqual(resolved, route)

    def test_route_bands_stay_sorted_over_small_runs(self) -> None:
        device = torch.device("cuda")
        case = SmallSystemCase(device, 207)
        bands = torch.ops.deepmd.graph_fitting_energy_gradient_route_bands(
            case.x.get_device(), case.ws[0].shape[1], case.din, 4096
        )
        bounds = [int(bound) for bound in bands]
        self.assertTrue(all(a < b for a, b in itertools.pairwise(bounds)))
        self.assertEqual(bounds[-1], 4096)


if __name__ == "__main__":
    unittest.main()
