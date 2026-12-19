# SPDX-License-Identifier: LGPL-3.0-or-later
"""Freeze-time measurement of the fitting route of the canonical DPA1 chain.

The fitting pass of ``deepmd::dpa1_canonical_energy_force`` (P2.1) evaluates
its network over runs of nodes either through the per-layer SIMT kernels or
through the fused panel kernel, in one of the shapes compiled for the hidden
width. Every route evaluates the same contractions in the same order and so
returns the same bits; the routes differ only in speed. The operator derives
a route from rules -- the fp32 ridge of the device against the arithmetic
intensity of the per-layer kernels, the panel and wave counts of the run --
when it is given no table.

At freeze time, on the deployment device, :func:`tune_fitting_routes`
measures instead which route serves each run size and records the result as a
fitting-route table, which names a route only where the measurement departs
from the rules and leaves them every other run size, so that the frozen
program runs the code of an untuned one wherever the two agree. The table
carries the fingerprint of the device it was measured on; another device
falls back to the rules. Pass the table to
:func:`deepmd.kernels.cuda.graph_fitting.set_fitting_route_table` before the
export, and it is baked into the frozen program as a literal argument of the
operator; write the same list next to the artifact with
:func:`save_route_table` so a deployment can reload it through
``DP_FITTING_ROUTE_TABLE``.

The run sizes are divided into bands between which no compared route changes
its number of waves and no rule changes its route
(``deepmd::graph_fitting_energy_gradient_route_bands``). A route is fastest
over a whole band only if the fill of its last wave does not decide; the
measurement therefore samples both ends of every band. Each sample times the
compared routes as replays of a captured CUDA graph of the route-selecting
operator (``deepmd::graph_fitting_energy_gradient_route``), alternating the
routes of every replay round so that each runs at the clocks of a lightly
loaded board. A route other than that of the rules is a candidate only where
its median gain over the rules exceeds :data:`TIE` and the half-range of its
gains over the samples of its band; the lower end of the first band is a
sample like every other band end. This port stops short of the upstream
trains of consecutive
single-route replays that time a board held at its power limit; on the air-
cooled V100 of the deployment host the board idles between LAMMPS steps
enough that the alternating-replay gain is the one a deployment sees.

The measurement asks the queries of that operator
(``deepmd::graph_fitting_energy_gradient_route_fingerprint``, ``_choices``,
``_bands`` and ``_rule``), which answer for the fused shapes of the isolated
kernels_cuda library: the width of 128 and the small panels of S4 among
them. The queries ``deepmd::graph_fitting_route_*`` of the production
operator library answer for the shapes of that library, which the operator
of the canonical DPA1 chain does not run.

The measurement needs a CUDA device, the operator library, and the fitting
network; it runs on synthetic activations, since the fitting kernels take the
same time whatever the values are.
"""

from __future__ import (
    annotations,
)

import json
import logging
import os
import statistics
from typing import (
    TYPE_CHECKING,
)

import torch

if TYPE_CHECKING:
    from deepmd.kernels.cuda.graph_fitting import (
        FittingArguments,
    )

__all__ = [
    "PER_LAYER",
    "ROUTE_TABLE_MAGIC",
    "RULES",
    "TIE",
    "route_table_for_choice",
    "save_route_table",
    "tune_fitting_routes",
]

log = logging.getLogger(__name__)

#: First word of a fitting-route table (graph_fitting.cu).
ROUTE_TABLE_MAGIC = 0x52545431
#: Route of the per-layer kernels (graph_ops.h).
PER_LAYER = -1
#: Choice of a table that leaves the run to the rules of the operator.
RULES = 0
#: Relative gain within which a route counts as equally fast as that of the
#: rules. A route other than that of the rules is recorded only where its
#: median gain over the rules exceeds its bound -- the tie or a larger
#: half-range of its gains over the samples of its band. The tie is the
#: run-to-run noise of the alternating replays on an air-cooled board: one
#: pair of routes of a width-256 network measured 4 % apart one way inside a
#: freeze and 2 % the other way in a session of its own, and the fused shape
#: recorded on that margin ran slower than the rules in the LAMMPS step.
TIE = 0.05
#: Timed replay rounds of every route, alternating the routes within a round.
ROUNDS = 7
#: Replays of one route inside one captured graph.
CAPTURE_REPLAYS = 3
#: Hidden activation scale of the synthetic activations; any finite values
#: time the same.
SYNTHETIC_SCALE = 0.05


#: Name of the route-selecting twin operator of the isolated kernels_cuda
#: library, whose freeze-time queries answer for the shapes that it runs.
ROUTE_OPERATOR = "graph_fitting_energy_gradient_route"


def _route_ops() -> tuple[torch._ops.OpOverloadPacket, ...] | None:
    # The queries carry the name of the twin: the route query operators of the
    # production library (graph_fitting_route_*) answer for other shapes.
    ops = tuple(
        getattr(torch.ops.deepmd, f"{ROUTE_OPERATOR}{suffix}", None)
        for suffix in ("_fingerprint", "_choices", "_bands", "_rule", "")
    )
    if all(isinstance(op, torch._ops.OpOverloadPacket) for op in ops):
        return ops
    return None


def route_table_for_choice(fingerprint: list[int], choice: int) -> list[int]:
    """Build a one-interval table that answers ``choice`` at every run size.

    The measurement forces a candidate route through the operator with this
    table; an empty ``choice`` of the rules needs no table at all.
    """
    if choice == RULES:
        return []
    return [ROUTE_TABLE_MAGIC, *fingerprint, 1, choice]


def _sample_inputs(
    network: FittingArguments,
    bias_atom_e: torch.Tensor,
    nodes: int,
    ntypes: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.randn(
        (nodes, int(network.weights[0].shape[0])),
        device=bias_atom_e.device,
        dtype=torch.float32,
        generator=generator,
    )
    x = x * SYNTHETIC_SCALE
    atype = torch.randint(
        0, max(ntypes, 1), (nodes,), device=bias_atom_e.device, generator=generator
    )
    seed = torch.ones(nodes, dtype=torch.float64, device=bias_atom_e.device)
    return x, atype, seed


def _capture_route(
    network: FittingArguments,
    bias_atom_e: torch.Tensor,
    ntypes: int,
    nodes: int,
    route: int,
    fingerprint: list[int],
) -> tuple[torch.cuda.CUDAGraph, tuple[torch.Tensor, ...]]:
    """Capture one CUDA graph of ``CAPTURE_REPLAYS`` calls of ``route``.

    The sample inputs are returned beside the graph: a captured graph reads
    its input tensors by address, so they must outlive every replay.
    """
    generator = torch.Generator(device=bias_atom_e.device)
    generator.manual_seed(0x52545431)
    x, atype, seed = _sample_inputs(network, bias_atom_e, nodes, ntypes, generator)
    table = route_table_for_choice(fingerprint, route)
    # One eager call warms the dispatcher and the shape checks.
    torch.ops.deepmd.graph_fitting_energy_gradient_route(
        x,
        atype,
        network.weights,
        network.biases,
        network.residuals,
        network.head_weight,
        network.head_bias,
        bias_atom_e,
        network.activation,
        seed,
        0,
        table,
    )
    stream = torch.cuda.Stream(device=bias_atom_e.device)
    graph = torch.cuda.CUDAGraph()
    # One private memory pool per captured graph: the routes of a sample are
    # replayed interleaved, and graphs sharing the default capture pool would
    # overwrite each other's intermediates.
    pool = torch.cuda.graph_pool_handle()
    with torch.cuda.graph(graph, stream=stream, pool=pool):
        for _ in range(CAPTURE_REPLAYS):
            torch.ops.deepmd.graph_fitting_energy_gradient_route(
                x,
                atype,
                network.weights,
                network.biases,
                network.residuals,
                network.head_weight,
                network.head_bias,
                bias_atom_e,
                network.activation,
                seed,
                0,
                table,
            )
    return graph, (x, atype, seed)


def _time_routes(
    graphs: dict[int, torch.cuda.CUDAGraph],
    rounds: int,
) -> dict[int, float]:
    """Median milliseconds per operator call of every captured route.

    The replays alternate the routes within every round, so each runs at the
    clocks of a lightly loaded board.
    """
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize()
    times: dict[int, list[float]] = {route: [] for route in graphs}
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        for route, graph in graphs.items():
            start.record()
            graph.replay()
            stop.record()
            torch.cuda.synchronize()
            times[route].append(start.elapsed_time(stop) / CAPTURE_REPLAYS)
    return {route: statistics.median(samples) for route, samples in times.items()}


def tune_fitting_routes(
    network: FittingArguments,
    bias_atom_e: torch.Tensor,
    *,
    ntypes: int = 4,
    max_nodes: int | None = None,
    rounds: int = ROUNDS,
) -> list[int]:
    """Measure the fitting routes of ``network`` on the current device.

    Parameters
    ----------
    network
        Fitting operator arguments (``fitting_operator_arguments(fit)``).
    bias_atom_e
        Per-type energy bias of the model, fp64 on the device.
    ntypes
        Node types of the synthetic samples.
    max_nodes
        Largest run size measured; the choice of the last band extends beyond
        it. Defaults to the node tile of the deployment (the run size the
        canonical operator evaluates).
    rounds
        Timed replay rounds of every route at every sample.

    Returns
    -------
    list[int]
        The fitting-route table: the magic word, the fingerprint of the
        device, the interval count, the inclusive upper bounds of all but the
        last interval and one choice per interval, where a choice is the key
        of a fused shape, :data:`PER_LAYER`, or :data:`RULES` -- the last
        wherever the measurement agreed with the rules.
    """
    ops = _route_ops()
    if ops is None:
        log.warning("fitting route operators are not loaded; keeping the rules.")
        return []
    (
        fingerprint_op,
        choices_op,
        bands_op,
        rule_op,
        _route_op,
    ) = ops
    device_index = bias_atom_e.get_device()
    width = int(network.weights[0].shape[1])
    din = int(network.weights[0].shape[0])
    if max_nodes is None:
        # The node tile of the deployment pipeline (graph_fitting.node_tile);
        # read directly so this module overlays onto environments whose
        # graph_fitting predates it.
        value = os.environ.get("DP_NODE_TILE")
        max_nodes = int(value) if value is not None else 131072
    fingerprint = list(fingerprint_op(device_index))
    bands = [int(bound) for bound in bands_op(device_index, width, din, max_nodes)]
    # Sample both ends of every band, the lower end of the first one being a
    # single node, deduplicated in increasing order. The first band is the
    # one a small system runs in, far below its upper end: a route that wins
    # there alone does not take the band.
    samples = sorted({1, *(min(bound, max_nodes) for bound in bands)})
    rule_of_sample = {}
    routes_of_sample = {}
    for nodes in samples:
        rule_of_sample[nodes] = int(rule_op(network.weights, nodes))
        routes_of_sample[nodes] = [
            int(key) for key in choices_op(device_index, width, nodes)
        ]
    # Median time of every route at every sample, the routes alternating
    # within a measurement round so the clocks see a lightly loaded board.
    timings: dict[int, dict[int, float]] = {}
    for nodes in samples:
        routes = sorted({rule_of_sample[nodes], *routes_of_sample[nodes]})
        if PER_LAYER not in routes:
            routes.append(PER_LAYER)
        graphs = {}
        keepalive: list[tuple[torch.Tensor, ...]] = []
        for route in routes:
            graph, inputs = _capture_route(
                network, bias_atom_e, ntypes, nodes, route, fingerprint
            )
            graphs[route] = graph
            keepalive.append(inputs)
        timings[nodes] = _time_routes(graphs, rounds)
        del keepalive
        log.info(
            "fitting routes @%d nodes: %s",
            nodes,
            {
                ("per-layer" if r == PER_LAYER else f"route {r}"): f"{t:.3f} ms"
                for r, t in sorted(timings[nodes].items())
            },
        )
    # A departure from the rules must win its whole band: both sample ends
    # agree on the same winner beyond the tie. Of the routes that do, the
    # fastest at the ends of the band takes it, by the median of its gains over
    # the rules; the rules themselves otherwise. Consecutive bands with the
    # same winner merge into one interval; the bound recorded for every
    # non-last interval is the band end where the previous choice was decided
    # (the layout of graph_fitting.cu: n - 1 inclusive upper bounds and n
    # choices).
    choices: list[int] = []
    bounds: list[int] = []
    for index, bound in enumerate(bands):
        lower = bands[index - 1] + 1 if index else 1
        ends = [n for n in samples if lower <= n <= bound]
        if not ends:
            continue
        rule = rule_of_sample[ends[-1]]
        winner = rule
        best_gain = 0.0
        candidates = set(timings[ends[-1]]) - {rule}
        for route in sorted(candidates):
            gains = [
                1.0 - timings[n][route] / timings[n][rule]
                for n in ends
                if route in timings[n] and timings[n][rule] > 0.0
            ]
            if not gains:
                continue
            half_range = (max(gains) - min(gains)) / 2.0
            gain = statistics.median(gains)
            if gain > max(TIE, half_range) and gain > best_gain:
                winner = route
                best_gain = gain
        if choices and choices[-1] == winner:
            continue
        if choices:
            bounds.append(int(bands[index - 1]))
        choices.append(winner)
    if not choices:
        return []
    # The table layout of graph_fitting.cu: magic, fingerprint, interval
    # count, the inclusive upper bounds of all but the last interval and one
    # choice per interval. table_choice rejects any other length, so guard it
    # here and fall back to the rules rather than bake a dead table.
    table = [
        ROUTE_TABLE_MAGIC,
        *fingerprint,
        len(choices),
        *bounds,
        *choices,
    ]
    if len(table) != 13 + 2 * len(choices) - 1:
        log.warning("assembled fitting-route table is malformed; keeping rules")
        return []
    return table


def save_route_table(table: list[int], path: str) -> None:
    """Write a fitting-route table next to an artifact for later reload."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump([int(value) for value in table], handle)
