# SPDX-License-Identifier: LGPL-3.0-or-later
"""CUDA bindings for compact canonical compressed DPA1 deployment."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

if TYPE_CHECKING:
    from deepmd.pt_expt.utils.canonical_graph import (
        CanonicalGraph,
    )

__all__ = [
    "canonical_model_eligible",
    "dpa1_canonical_compress_energy_force",
    "ensure_registered",
    "op_available",
]

#: Version tag of the compact canonical custom-op chain. 1 is the P0 chain
#: (compress -> fitting fwd -> fitting bwd -> compress bwd ->
#: edge_force_virial -> frame_scalar_sum); 2 folds the fitting into one
#: energy-gradient operator and assembles the force in 2^32 fixed point
#: inside the compress backward (dpa1_canonical_force_virial), which needs
#: no source CSR; 3 routes the fitting pass of the single operator through
#: the SIMT panel / per-layer kernels of P2.1 under a freeze-time
#: fitting-route table carried as a literal argument. The chain a frozen
#: artifact carries is self-describing through its wrapper operator list.
CANONICAL_OP_CHAIN_VERSION = 3

#: Escape hatch of the canonical export's fail-fast eligibility (P3.10):
#: when set, an fp64 model or a fitting layer timestep falls back to the
#: graph lower silently again, as before.
_ALLOW_FALLBACK_ENV = "DP_ALLOW_CANONICAL_FALLBACK"


def _canonical_fail_fast_reasons(model: Any) -> list[str]:
    """Why an explicit canonical export must refuse this model (P3.10).

    The reference path silently reroutes an fp64 model (or a fitting with a
    layer timestep) to the dense / nlist lower, which fails much later at
    trace time with no pointer back to the cause. The canonical kernels
    require fp32 model parameters and ``resnet_dt=false``; naming the
    violated condition here turns that late failure into an early, explained
    one. ``DP_ALLOW_CANONICAL_FALLBACK=1`` restores the silent fallback.
    """
    import os

    if os.environ.get(_ALLOW_FALLBACK_ENV) == "1":
        return []
    reasons = []
    atomic_model = getattr(model, "atomic_model", None)
    descriptor = getattr(atomic_model, "descriptor", None)
    fitting = getattr(atomic_model, "fitting_net", None)
    if descriptor is not None:
        tensors = []
        compress = getattr(descriptor, "compress_data", None)
        if compress:
            tensors.append(compress[0])
        se = getattr(descriptor, "se_atten", None)
        if se is not None:
            tensors += [
                statistic
                for statistic in (
                    getattr(se, "mean", None),
                    getattr(se, "stddev", None),
                    getattr(se, "type_embd_data", None),
                )
                if statistic is not None
            ]
        if any(tensor.dtype != torch.float32 for tensor in tensors):
            reasons.append(
                "the model's parameters are not fp32 (the canonical "
                "kernels compute fp32)"
            )
    if fitting is not None:
        networks = getattr(fitting, "nets", None)
        layers = getattr(networks, "_networks", None)
        if layers:
            try:
                hidden = layers[0].layers[:-1]
            except (AttributeError, IndexError, TypeError):
                hidden = []
            if any(getattr(layer, "idt", None) is not None for layer in hidden):
                reasons.append("the fitting uses a layer timestep (resnet_dt=true)")
            weights = [
                getattr(layer, "w", None)
                for layer in hidden
                if getattr(layer, "w", None) is not None
            ]
            if any(weight.dtype != torch.float32 for weight in weights):
                reasons.append("the fitting's weights are not fp32")
    return reasons


_cpu_library: torch.library.Library | None = None


def canonical_model_eligible(model: Any) -> bool:
    """Return whether a model can use the no-mask compact deployment ABI."""
    atomic_model = getattr(model, "atomic_model", None)
    descriptor = getattr(atomic_model, "descriptor", None)
    fitting = getattr(atomic_model, "fitting_net", None)
    if descriptor is None or fitting is None:
        return False
    if not descriptor.get_geo_compress():
        return False
    se = descriptor.se_atten
    if getattr(se, "tebd_input_mode", None) == "concat":
        # This is a canonical-only specialization. Do not turn on the
        # generic CUDA strip op, which requires a radial net and a gate.
        if not _concat_eligible(descriptor):
            return False
    elif getattr(se, "_apumd_enable", False):
        if (
            se.attn_layer != 0
            or se.tebd_input_mode != "strip"
            or se.lmax != 1
            or se.mean.dtype != torch.float32
            or descriptor.compress_data[0].dtype != torch.float32
            or descriptor.type_embd_data.dtype != torch.float32
            or int(se.neuron[-1]) > 256
            or not 0 < int(se.axis_neuron) <= min(16, int(se.neuron[-1]))
        ):
            return False
    else:
        eligible = getattr(descriptor, "_fused_eligible", None)
        if not callable(eligible) or not bool(eligible("cuda")):
            return False
    # P3.3: excluded type pairs fold into the type-pair gate (the -1
    # sentinel), so a pair exclusion no longer disqualifies the compact
    # lower -- as long as the exclusion the model carries is exactly the
    # descriptor's own (the artifact the fold reads); anything else keeps
    # the reference path.
    if atomic_model.pair_excl is not None:
        model_pairs = set()
        getter = getattr(atomic_model.pair_excl, "get_exclude_types", None)
        if callable(getter):
            model_pairs = {tuple(sorted(pair)) for pair in getter()}
        descriptor_pairs = {
            tuple(sorted(pair))
            for pair in (getattr(descriptor.se_atten, "exclude_types", None) or [])
        }
        if model_pairs != descriptor_pairs:
            return False
    if getattr(atomic_model, "atom_excl", None) is not None:
        return False
    # P3.10: an explicit canonical export refuses an fp64 model or a
    # fitting layer timestep here -- with the reason -- instead of letting
    # the reference path silently reroute to the dense lower and fail at
    # trace time. The escape hatch restores the silent fallback.
    fail_fast = _canonical_fail_fast_reasons(model)
    if fail_fast:
        raise ValueError(
            "an explicit canonical export cannot serve this model: "
            + "; ".join(fail_fast)
            + ". The canonical kernels require fp32 model parameters and "
            "resnet_dt=false; set "
            f"{_ALLOW_FALLBACK_ENV}=1 to restore the silent fallback to "
            "the graph lower."
        )
    from deepmd.kernels.cuda.dpa1.graph_compress import (
        mega_eligible,
    )
    from deepmd.kernels.cuda.graph_fitting import (
        fitting_eligible,
    )

    if not (mega_eligible(descriptor) and fitting_eligible(fitting)):
        return False
    # The P1 chain folds the force in fixed point inside the compress
    # backward; an operator library without that entry cannot serve the
    # canonical lower and the exporter should fall back to the graph lower.
    return fold_op_available()


def _concat_op_available() -> bool:
    return isinstance(
        getattr(torch.ops.deepmd, "dpa1_canonical_energy_force_concat", None),
        torch._ops.OpOverloadPacket,
    )


def _concat_eligible(desc: Any) -> bool:
    """Require the native per-type or per-pair table and the matching CUDA library."""
    se = desc.se_atten
    if not hasattr(desc, "concat_grid") or not _concat_op_available():
        return False
    table = desc.compress_data[0]
    width = int(se.neuron[-1])
    return (
        not getattr(se, "_apumd_enable", False)
        and not getattr(se, "_apumd_force_two_side_strip", False)
        and not getattr(se, "_apumd_pad_slots", False)
        and se.attn_layer == 0
        and se.lmax == 1
        and se.set_davg_zero
        and not se.exclude_types
        and not se.resnet_dt
        and se.env_protection == 0
        and not se.env_mat.use_exp_switch
        and se.mean.dtype == se.stddev.dtype == torch.float32
        and table.dtype == desc.type_embd_data.dtype == torch.float32
        and table.ndim == 4
        and table.shape[0] == (se.ntypes if se.type_one_side else se.ntypes**2)
        and table.shape[2:] == (6, width)
        and 0 < int(se.axis_neuron) <= min(16, width)
        and width <= 256
    )


def _descriptor_type_mode(desc: Any) -> int:
    """Encode one-side, two-side, and APUMD two-side gate semantics."""
    return (
        2
        if getattr(desc.se_atten, "_apumd_enable", False)
        else int(desc.se_atten.type_one_side)
    )


def fold_op_available() -> bool:
    """Return whether the fixed-point force fold operator is loaded."""
    fold = getattr(torch.ops.deepmd, "dpa1_canonical_force_virial", None)
    single = getattr(torch.ops.deepmd, "dpa1_canonical_energy_force", None)
    return isinstance(fold, torch._ops.OpOverloadPacket) and isinstance(
        single, torch._ops.OpOverloadPacket
    )


def single_op_available() -> bool:
    """Return whether the single fused canonical energy-force operator is loaded."""
    single = getattr(torch.ops.deepmd, "dpa1_canonical_energy_force", None)
    return isinstance(single, torch._ops.OpOverloadPacket)


def pad_op_available() -> bool:
    """Return whether the energy-force operator with the empty neighbor
    slots of the TF backend is loaded.
    """
    single = getattr(torch.ops.deepmd, "dpa1_canonical_energy_force_pad", None)
    return isinstance(single, torch._ops.OpOverloadPacket)


def _apumd_pad_moment_table(desc: Any, width: int, ng: int, types: int) -> torch.Tensor:
    """The empty-slot moment rows of a descriptor converted from the TF
    backend, fp32 and zero-padded to the bucket ``width`` like the tables.

    ``types`` is the row count of the gate table, one more than the real
    types: the row of the padding type is zero. A constant of the program:
    traced like the other tables of the operator, an expression of the
    weights that the export keeps or evaluates.
    """
    se = desc.se_atten
    with torch.no_grad():
        row = torch.as_tensor(se.apumd_pad_moment()).to(torch.float32)
    if row.shape[0] < types:
        row = torch.nn.functional.pad(row, (0, 0, 0, 0, 0, types - int(row.shape[0])))
    if width != ng:
        row = torch.nn.functional.pad(row, (0, width - ng))
    return row.contiguous()


def op_available() -> bool:
    """Return whether both compact canonical descriptor operators are loaded."""
    forward = getattr(torch.ops.deepmd, "dpa1_canonical_compress", None)
    backward = getattr(torch.ops.deepmd, "dpa1_canonical_compress_backward", None)
    fold = getattr(torch.ops.deepmd, "dpa1_canonical_force_virial", None)
    single = getattr(torch.ops.deepmd, "dpa1_canonical_energy_force", None)
    return (
        isinstance(forward, torch._ops.OpOverloadPacket)
        and isinstance(backward, torch._ops.OpOverloadPacket)
        and isinstance(fold, torch._ops.OpOverloadPacket)
        and isinstance(single, torch._ops.OpOverloadPacket)
    )


#: Fitting-route table of the deployment device (P2.1), installed by a freeze
#: path that ran the measurement (deepmd.kernels.cuda.fitting_routes) before
#: the export; ``DP_FITTING_ROUTE_TABLE`` names a JSON file with the same
#: list. The table is baked into the frozen program as a literal argument of
#: the single operator and carries the fingerprint of the device it was
#: measured on, so another device falls back to the dispatch rules.
_ROUTE_TABLE: list[int] | None = None


def set_fitting_route_table(table: list[int]) -> None:
    """Install the fitting-route table the next export bakes in."""
    global _ROUTE_TABLE
    _ROUTE_TABLE = list(table)


def _fitting_route_table() -> list[int]:
    """Resolve the fitting-route table to pass to the single operator."""
    global _ROUTE_TABLE
    if _ROUTE_TABLE is not None:
        return list(_ROUTE_TABLE) or [0]
    import os

    path = os.environ.get("DP_FITTING_ROUTE_TABLE")
    if path and os.path.isfile(path):
        import json

        with open(path, encoding="utf-8") as handle:
            table = json.load(handle)
        if isinstance(table, list) and all(isinstance(v, int) for v in table):
            _ROUTE_TABLE = list(table) or [0]
            return list(_ROUTE_TABLE)
    return [0]


#: Whether the compress launch-tuning table of the deployment device (P2.3)
#: has been installed into the kernel library for this process.
_launch_table_installed = False

#: Whether the low-rank radial analysis of P2b.5 already ran in this
#: process (it prints once, at the freeze that sets
#: ``DP_COMPRESS_LOW_RANK_REPORT=1``).
_low_rank_reported = False


def _low_rank_freeze_report(desc: Any) -> None:
    """Print the SVD low-rank radial analysis of a descriptor once.

    The analysis (P2b.5) answers whether a low-rank basis reproduces every
    channel and slope of the tabulated geometric net to the 1e-8 criterion
    and how much table storage it would save. It is a freeze-time decision
    aid: the deployed artifacts keep the direct table until the kernel grows
    a low-rank read mode, so a deployment never pays for it.
    """
    global _low_rank_reported
    if _low_rank_reported:
        return
    import logging
    import os

    if os.environ.get("DP_COMPRESS_LOW_RANK_REPORT", "") != "1":
        return
    from deepmd.kernels.cuda.dpa1.graph_compress import (
        low_rank_radial_analysis,
    )

    report = low_rank_radial_analysis(desc.compress_data[0])
    logging.getLogger(__name__).info("DPA1 low-rank radial analysis: %s", report)
    _low_rank_reported = True


def _resolve_force_route(graph: Any, do_atomic_virial: bool) -> str:
    """Resolve the force-assembly route of one evaluation (P3.9).

    ``fold`` accumulates 2^32 fixed-point words inside the compress backward
    (bitwise reproducible, no source CSR); ``gather`` materializes the
    per-edge gradient and reduces it over the dual CSR
    (``canonical_edge_force_virial``). The choice follows the per-device
    table the freeze measured (the trailing section of the launch-tuning
    table, ``dpa1_force_route``); absent a measurement the rule keeps the
    fold at every size -- the two assemblies measured within two percent of
    each other on a synthetic 97k-node V100 graph while the real-model P2b
    measurement found the gather ahead at 100k, so the winner is a per-model
    property the freeze measures (``p3_route_bench.py`` is the A/B harness;
    the winner rides ``DP_COMPRESS_LAUNCH_TABLE``'s route section).

    A per-atom-virial request stays on the fold so the single operator owns
    the atomic-virial output without a per-edge gradient. Both fold and
    gather now use the source attribution of the dense graph route. A
    deterministic request (``DP_FORCE_DETERMINISTIC=1`` or the deterministic
    edge order flag) and a graph without a real source CSR (the
    DP_EXP_SKIP_SOURCE_CSR placeholder, P3.8) also keep the fold.
    ``DP_COMPRESS_FORCE_ROUTE=fold|gather`` overrides everything, for
    measurement and for consumers that own the convention.
    """
    import os

    forced = os.environ.get("DP_COMPRESS_FORCE_ROUTE", "").strip().lower()
    if forced in ("fold", "gather"):
        return forced
    if do_atomic_virial:
        return "fold"
    deterministic = any(
        os.environ.get(name) == "1"
        for name in ("DP_FORCE_DETERMINISTIC", "DP_EXP_DETERMINISTIC_EDGE_ORDER")
    )
    has_source_csr = (
        getattr(graph, "source_order", None) is not None
        and getattr(graph, "source_row_ptr", None) is not None
        and not getattr(graph, "source_csr_placeholder", False)
    )
    if deterministic or not has_source_csr:
        return "fold"
    route_op = getattr(torch.ops.deepmd, "dpa1_force_route", None)
    if not isinstance(route_op, torch._ops.OpOverloadPacket):
        return "fold"
    node_count = graph.destination_row_ptr.shape[0] - 1
    properties = torch.cuda.get_device_properties(graph.edge_vec.device)
    route = int(
        route_op(
            graph.edge_vec.device.index or 0,
            node_count,
            properties.multi_processor_count,
            True,
            deterministic,
        )
    )
    return "gather" if route == 1 else "fold"


def _install_launch_table() -> None:
    """Install the per-device compress launch table named by the environment.

    ``DP_COMPRESS_LAUNCH_TABLE`` points at the JSON a freeze-time pass saved
    next to the artifact (``dpa1_compress_tuning_table``); installing it
    makes the first evaluation of a deployment run with the launch
    configurations its freeze measured, instead of re-timing on first use.
    A table of another device fingerprint installs nothing and the runtime
    scan decides as before.
    """
    global _launch_table_installed
    if _launch_table_installed:
        return
    _launch_table_installed = True
    import json
    import os

    install = getattr(torch.ops.deepmd, "dpa1_compress_install_tuning_table", None)
    if not isinstance(install, torch._ops.OpOverloadPacket):
        return
    path = os.environ.get("DP_COMPRESS_LAUNCH_TABLE")
    if not path or not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as handle:
        table = json.load(handle)
    if isinstance(table, list) and all(isinstance(v, int) for v in table):
        installed = int(install(table))
        if installed:
            pass


def _forward_fake(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    type_embedding: torch.Tensor,
    average: torch.Tensor,
    inverse_stddev: torch.Tensor,
    degree_gain: torch.Tensor,
    table: torch.Tensor,
    gate_table: torch.Tensor,
    type_one_side: int,
    concatenate_type_embedding: int,
    write_rotation: int,
    smooth: int,
    axis: int,
    lower: float,
    upper: float,
    table_max: float,
    stride0: float,
    stride1: float,
    rcut: float,
    rcut_smooth: float,
    protection: float,
    neighbors: float,
    basis_dim: int,
) -> tuple[torch.Tensor, ...]:
    del (
        source,
        destination_row_ptr,
        average,
        inverse_stddev,
        degree_gain,
        gate_table,
        type_one_side,
        smooth,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smooth,
        protection,
        neighbors,
    )
    node_count = atype.shape[0]
    width = (
        table.shape[-1]
        if table.ndim == 4
        else table.shape[1] // (16 if table.dtype == torch.uint8 else 6)
    )
    output_width = width * axis + (
        type_embedding.shape[1] if concatenate_type_embedding else 0
    )
    return (
        edge_vec.new_empty(node_count, output_width),
        edge_vec.new_empty(
            node_count if write_rotation else 0,
            width,
            3,
        ),
        edge_vec.new_empty(node_count, basis_dim, width),
    )


def _backward_fake(
    descriptor_gradient: torch.Tensor,
    rotation_gradient: torch.Tensor | None,
    moment: torch.Tensor,
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    average: torch.Tensor,
    inverse_stddev: torch.Tensor,
    degree_gain: torch.Tensor,
    table: torch.Tensor,
    gate_table: torch.Tensor,
    type_one_side: int,
    smooth: int,
    axis: int,
    lower: float,
    upper: float,
    table_max: float,
    stride0: float,
    stride1: float,
    rcut: float,
    rcut_smooth: float,
    protection: float,
    neighbors: float,
) -> torch.Tensor:
    del (
        descriptor_gradient,
        rotation_gradient,
        moment,
        source,
        destination_row_ptr,
        atype,
        average,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
        type_one_side,
        smooth,
        axis,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smooth,
        protection,
        neighbors,
    )
    return torch.empty_like(edge_vec)


def _force_virial_fake(
    descriptor_gradient: torch.Tensor,
    moment: torch.Tensor,
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    average: torch.Tensor,
    inverse_stddev: torch.Tensor,
    degree_gain: torch.Tensor,
    table: torch.Tensor,
    gate_table: torch.Tensor,
    type_one_side: int,
    smooth: int,
    axis: int,
    lower: float,
    upper: float,
    table_max: float,
    stride0: float,
    stride1: float,
    rcut: float,
    rcut_smooth: float,
    protection: float,
    neighbors: float,
    n_node: torch.Tensor,
    want_atom_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        descriptor_gradient,
        moment,
        source,
        destination_row_ptr,
        average,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
        type_one_side,
        smooth,
        axis,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smooth,
        protection,
        neighbors,
    )
    node_count = atype.shape[0]
    frame_count = n_node.shape[0]
    return (
        edge_vec.new_empty(node_count, 3, dtype=torch.float64),
        edge_vec.new_empty(frame_count, 9, dtype=torch.float64),
        edge_vec.new_empty(
            node_count if want_atom_virial else 0, 9, dtype=torch.float64
        ),
    )


def _cpu_force_virial(*args: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU reference of the fixed-point fold: the legacy backward plus a
    source-attributed force/virial scatter in fp64.

    The CUDA operator accumulates integer words; this reference follows the
    same attribution (force = sum(dst) - sum(src) per node, each edge's
    -g (x) r term attributed to its source node) in floating point.
    """
    (
        descriptor_gradient,
        moment,
        edge_vec,
        source,
        destination_row_ptr,
        atype,
        average,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
        type_one_side,
        smooth,
        axis,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smooth,
        protection,
        neighbors,
        n_node,
        want_atom_virial,
    ) = args
    edge_gradient = _cpu_backward(
        descriptor_gradient,
        None,
        moment,
        edge_vec,
        source,
        destination_row_ptr,
        atype,
        average,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
        type_one_side,
        smooth,
        axis,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smooth,
        protection,
        neighbors,
    )
    node_count = atype.shape[0]
    frame_count = n_node.shape[0]
    physical_edge_count = int(destination_row_ptr[-1])
    g = edge_gradient[:physical_edge_count].to(torch.float64)
    r = edge_vec[:physical_edge_count].to(torch.float64)
    src = source[:physical_edge_count].to(torch.int64)
    dst = torch.repeat_interleave(
        torch.arange(node_count, dtype=torch.int64, device=edge_vec.device),
        destination_row_ptr[1:] - destination_row_ptr[:-1],
        output_size=physical_edge_count,
    )
    force = torch.zeros(node_count, 3, dtype=torch.float64, device=edge_vec.device)
    force.index_add_(0, dst, g)
    force.index_add_(0, src, -g)
    terms = (-g).unsqueeze(2) * r.unsqueeze(1)
    node_virial = torch.zeros(
        node_count, 9, dtype=torch.float64, device=edge_vec.device
    )
    node_virial.index_add_(0, src, terms.reshape(physical_edge_count, 9))
    frame_row_ptr = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64, device=edge_vec.device),
            torch.cumsum(n_node, 0),
        )
    )
    virial = torch.zeros(frame_count, 9, dtype=torch.float64, device=edge_vec.device)
    for frame in range(frame_count):
        virial[frame] = node_virial[
            frame_row_ptr[frame] : frame_row_ptr[frame + 1]
        ].sum(0)
    atom_virial = node_virial if want_atom_virial else node_virial.new_empty(0, 9)
    return force, virial, atom_virial


def _energy_force_fake(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    type_embedding: torch.Tensor,
    average: torch.Tensor,
    inverse_stddev: torch.Tensor,
    degree_gain: torch.Tensor,
    table: torch.Tensor,
    gate_table: torch.Tensor,
    type_one_side: int,
    concatenate_type_embedding: int,
    smooth: int,
    axis: int,
    lower: float,
    upper: float,
    table_max: float,
    stride0: float,
    stride1: float,
    rcut: float,
    rcut_smooth: float,
    protection: float,
    neighbors: float,
    basis_dim: int,
    ws: list[torch.Tensor],
    bs: list[torch.Tensor],
    resnets: list[int],
    w_head: torch.Tensor,
    b_head: torch.Tensor,
    bias_atom_e: torch.Tensor,
    act: int,
    seed: torch.Tensor,
    n_node: torch.Tensor,
    tile: int,
    want_atom_virial: bool,
    route_table: list[int],
) -> tuple[torch.Tensor, ...]:
    del (
        source,
        destination_row_ptr,
        average,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
        type_one_side,
        concatenate_type_embedding,
        smooth,
        axis,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smooth,
        protection,
        neighbors,
        basis_dim,
        ws,
        bs,
        resnets,
        w_head,
        b_head,
        bias_atom_e,
        act,
        seed,
        tile,
        route_table,
    )
    node_count = atype.shape[0]
    frame_count = n_node.shape[0]
    return (
        edge_vec.new_empty(frame_count, 1, dtype=torch.float64),
        edge_vec.new_empty(node_count, 1, dtype=torch.float64),
        edge_vec.new_empty(node_count, 3, dtype=torch.float64),
        edge_vec.new_empty(frame_count, 9, dtype=torch.float64),
        edge_vec.new_empty(
            node_count if want_atom_virial else 0, 9, dtype=torch.float64
        ),
    )


def _energy_force_fake_pad(*args: Any) -> tuple[torch.Tensor, ...]:
    """Meta kernel of the pad variant: the outputs do not read the pad rows."""
    return _energy_force_fake(*args[:-1])


def _cpu_pad_moment(
    moment: torch.Tensor,
    descriptor: torch.Tensor,
    pad_moment: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    neighbors: float,
    type_one_side: int,
    concatenate_type_embedding: int,
    axis: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add the empty neighbor slots to the CPU moment and rebuild the
    descriptor row from it, as the CUDA forward does in its epilogue.
    """
    from deepmd.dpmodel.descriptor.dpa1 import apply_apumd_gr2d

    n_pad = neighbors - (destination_row_ptr[1:] - destination_row_ptr[:-1]).to(
        moment.dtype
    )
    moment = moment + pad_moment[atype.clamp_min(0)] * n_pad[:, None, None]
    gr = moment.permute(0, 2, 1)
    if int(type_one_side) == 2:
        grrg = apply_apumd_gr2d(gr, int(axis))
    else:
        grrg = torch.matmul(gr, gr[:, : int(axis), :].transpose(1, 2))
    grrg = grrg.reshape(gr.shape[0], -1)
    if int(concatenate_type_embedding):
        grrg = torch.cat([grrg, descriptor[:, moment.shape[2] * int(axis) :]], dim=-1)
    return moment, grrg


def _cpu_energy_force_pad(*args: Any) -> tuple[torch.Tensor, ...]:
    """CPU reference of the pad variant: the chain, with the empty-slot rows
    added to the moment between the forward and the fitting.
    """
    return _cpu_energy_force(*args[:-1], pad_moment=args[-1])


def _cpu_energy_force(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
    """CPU reference of the fused canonical operator: compose the CPU
    implementations of the compress forward, the tiled fitting and the
    fold's fp64 scatter, matching the CUDA operator's attribution.
    """
    (
        edge_vec,
        source,
        destination_row_ptr,
        atype,
        type_embedding,
        average,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
        type_one_side,
        concatenate_type_embedding,
        smooth,
        axis,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smooth,
        protection,
        neighbors,
        basis_dim,
        ws,
        bs,
        resnets,
        w_head,
        b_head,
        bias_atom_e,
        act,
        seed,
        n_node,
        tile,
        want_atom_virial,
        route_table,
    ) = args
    del route_table
    pad_moment = kwargs.get("pad_moment")
    # Through the operators, not the python references: whatever owns the
    # CPU dispatch of the descriptor operators answers here.
    descriptor, _rotation, moment = torch.ops.deepmd.dpa1_canonical_compress(
        edge_vec,
        source,
        destination_row_ptr,
        atype,
        type_embedding,
        average,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
        type_one_side,
        concatenate_type_embedding,
        0,
        smooth,
        axis,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smooth,
        protection,
        neighbors,
        basis_dim,
    )
    if pad_moment is not None:
        moment, descriptor = _cpu_pad_moment(
            moment,
            descriptor,
            pad_moment,
            destination_row_ptr,
            atype,
            neighbors,
            type_one_side,
            concatenate_type_embedding,
            axis,
        )
    from deepmd.kernels.cuda.graph_fitting import (
        _cpu_backward as fitting_cpu_backward,
        _cpu_forward as fitting_cpu_forward,
    )

    energy_raw, saved = fitting_cpu_forward(
        descriptor, atype, ws, bs, resnets, w_head, b_head, bias_atom_e, act
    )
    cotangent = fitting_cpu_backward(
        seed.reshape(-1, 1), saved, ws, bs, resnets, w_head, act
    )
    seed_flat = seed.reshape(-1, 1).to(torch.float64)
    atom_energy = energy_raw * seed_flat
    frame_count = n_node.shape[0]
    frame_row_ptr = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64, device=edge_vec.device),
            torch.cumsum(n_node, 0),
        )
    )
    energy = torch.zeros(frame_count, 1, dtype=torch.float64, device=edge_vec.device)
    for frame in range(frame_count):
        energy[frame] = atom_energy[
            frame_row_ptr[frame] : frame_row_ptr[frame + 1]
        ].sum()
    tail = (
        atype,
        average,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
        type_one_side,
        smooth,
        axis,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smooth,
        protection,
        neighbors,
        n_node,
        want_atom_virial,
    )
    force, virial, atom_virial = torch.ops.deepmd.dpa1_canonical_force_virial(
        cotangent.to(torch.float32),
        moment,
        edge_vec,
        source,
        destination_row_ptr,
        *tail,
    )
    del tile
    return energy, atom_energy, force, virial, atom_virial


def _generic_topology(
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    physical_edge_count = int(destination_row_ptr[-1].item())
    node_count = destination_row_ptr.shape[0] - 1
    destination = torch.repeat_interleave(
        torch.arange(node_count, dtype=torch.int64, device=source.device),
        destination_row_ptr[1:] - destination_row_ptr[:-1],
        output_size=physical_edge_count,
    )
    source_i64 = source.to(torch.int64)
    destination_storage = torch.zeros_like(source_i64)
    destination_storage[:physical_edge_count] = destination
    edge_index = torch.stack((source_i64, destination_storage))
    edge_mask = (
        torch.arange(
            source.shape[0],
            dtype=torch.int64,
            device=source.device,
        )
        < physical_edge_count
    )
    destination_order = torch.arange(
        source.shape[0],
        dtype=torch.int64,
        device=source.device,
    )
    return edge_index, edge_mask, destination_order


def _cpu_forward(*args: Any) -> tuple[torch.Tensor, ...]:
    from deepmd.kernels.cuda.dpa1.graph_compress import _cpu_forward as generic_forward

    edge_vec, source, destination_row_ptr, *tail = args
    edge_index, edge_mask, destination_order = _generic_topology(
        source,
        destination_row_ptr,
    )
    return generic_forward(
        edge_vec,
        edge_index,
        edge_mask,
        destination_order,
        destination_row_ptr,
        *tail[:12],
        True,
        *tail[12:],  # The schema already supplies basis_dim.
    )


def _cpu_backward(*args: Any) -> torch.Tensor:
    from deepmd.kernels.cuda.dpa1.graph_compress import (
        _cpu_backward as generic_backward,
    )

    descriptor_gradient, rotation_gradient, moment, edge_vec = args[:4]
    source, destination_row_ptr = args[4:6]
    tail = args[6:]
    edge_index, edge_mask, destination_order = _generic_topology(
        source,
        destination_row_ptr,
    )
    return generic_backward(
        descriptor_gradient,
        rotation_gradient,
        moment,
        edge_vec,
        edge_index,
        edge_mask,
        destination_order,
        destination_row_ptr,
        *tail[:9],
        True,
        *tail[9:],
    )


def ensure_registered() -> None:
    """Register fake and CPU implementations for compact canonical operators."""
    global _cpu_library
    if _cpu_library is not None or not op_available():
        return
    torch.library.register_fake("deepmd::dpa1_canonical_compress")(_forward_fake)
    torch.library.register_fake("deepmd::dpa1_canonical_compress_backward")(
        _backward_fake
    )
    torch.library.register_fake("deepmd::dpa1_canonical_force_virial")(
        _force_virial_fake
    )
    torch.library.register_fake("deepmd::dpa1_canonical_energy_force")(
        _energy_force_fake
    )
    if _concat_op_available():
        torch.library.register_fake("deepmd::dpa1_canonical_energy_force_concat")(
            _energy_force_fake
        )
    if pad_op_available():
        torch.library.register_fake("deepmd::dpa1_canonical_energy_force_pad")(
            _energy_force_fake_pad
        )
    # The python references own the CPU dispatch of the descriptor operators;
    # the fused single operator stays a python composite on CPU either way --
    # it routes through the descriptor operators registered above.
    _cpu_library = torch.library.Library("deepmd", "IMPL")
    _cpu_library.impl("dpa1_canonical_compress", _cpu_forward, "CPU")
    _cpu_library.impl(
        "dpa1_canonical_compress_backward",
        _cpu_backward,
        "CPU",
    )
    _cpu_library.impl(
        "dpa1_canonical_force_virial",
        _cpu_force_virial,
        "CPU",
    )
    _cpu_library.impl(
        "dpa1_canonical_energy_force",
        _cpu_energy_force,
        "CPU",
    )
    if _concat_op_available():
        _cpu_library.impl(
            "dpa1_canonical_energy_force_concat", _cpu_energy_force, "CPU"
        )
    if pad_op_available():
        _cpu_library.impl(
            "dpa1_canonical_energy_force_pad",
            _cpu_energy_force_pad,
            "CPU",
        )


def dpa1_canonical_compress_energy_force(
    desc: Any,
    fit: Any,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    type_embedding: torch.Tensor,
    ownership: torch.Tensor,
    atom_bias: torch.Tensor,
    do_atomic_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate compressed DPA1 from a compact canonical edge stream.

    Parameters
    ----------
    desc
        Geometrically compressed DPA1 descriptor.
    fit
        Compatible mixed-type energy fitting network.
    graph
        Compact destination-major graph.
    atype
        Flat node atom types with shape ``(N,)``.
    type_embedding
        Type embedding table.
    ownership
        Energy-contributing node mask with shape ``(N,)``.
    atom_bias
        Combined fitting and atomic-model energy bias.
    do_atomic_virial
        Whether to materialize per-node virial.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        Frame energy, atom energy, force, frame virial, and atom virial.
    """
    from deepmd.kernels.cuda.dpa1.graph_compress import (
        mega_eligible,
    )
    from deepmd.kernels.cuda.edge_force_virial import (
        ensure_registered as ensure_force_registered,
        frame_scalar_sum,
    )
    from deepmd.kernels.cuda.graph_fitting import (
        ensure_registered as ensure_fitting_registered,
    )

    ensure_registered()
    concat = getattr(desc.se_atten, "tebd_input_mode", None) == "concat"
    # The concat single op owns fitting and the force fold. Registering
    # the legacy chain here collides with the graph exporter's fake ops
    # when both packages are traced in one process.
    if not concat:
        ensure_fitting_registered()
        ensure_force_registered()
    _install_launch_table()
    # P3.8: a source-CSR placeholder (DP_EXP_SKIP_SOURCE_CSR=1) may only
    # serve a chain that never reads the source CSR. An atomic-virial
    # request must refuse it -- the per-atom virial of the source-attributed
    # legacy consumers is exactly what the placeholder zeroes -- and so must
    # the pre-single-op chain boundary, where a library without the single
    # operator (or a legacy CANONICAL_OP_CHAIN_VERSION < 2 artifact) falls
    # back to consumers that walk the source CSR.
    if getattr(graph, "source_csr_placeholder", False) and (
        do_atomic_virial or not single_op_available()
    ):
        raise ValueError(
            "DP_EXP_SKIP_SOURCE_CSR=1 emitted placeholder source-CSR "
            "pointers, which cannot serve "
            + (
                "a per-atom virial request"
                if do_atomic_virial
                else "the legacy (pre-single-operator) chain that reads the source CSR"
            )
            + "; rebuild the graph without the flag or drop the request"
        )
    if not mega_eligible(desc) or not op_available():
        raise ValueError("model is not eligible for compact canonical DPA1 inference")

    se = desc.se_atten
    from deepmd.pt_expt.utils.canonical_graph import (
        canonical_index_words,
    )

    source = canonical_index_words(graph.source).reshape(-1)
    # P3.2: a non-bucket channel count runs at the next instantiated width
    # with zero-padded tables; the first fitting weight is padded to match,
    # so the padding channels add nothing the fitting contraction sees.
    from deepmd.kernels.cuda.dpa1.graph_compress import (
        compress_table_segments,
        padded_compress_tables,
        padded_first_fitting_weight,
    )

    if concat:
        from deepmd.kernels.cuda.dpa1.graph_compress import _bucket_width

        if not _concat_eligible(desc):
            raise ValueError("canonical concat requires the fp32 concat CUDA operator")
        ng = int(se.neuron[-1])
        width = _bucket_width(ng)
        # No transpose or coefficient rescaling. The empty gate only
        # conveys the type count to the common single-operator interface.
        compress_data = desc.compress_data[0]
        if width != ng:
            compress_data = torch.nn.functional.pad(compress_data, (0, width - ng))
        gate_table = compress_data.new_empty((compress_data.shape[0], 0))
    else:
        compress_data, gate_table, width, ng = padded_compress_tables(desc)
        # Freeze-time low-rank radial report (P2b.5), once per process.
        _low_rank_freeze_report(desc)
    inverse_stddev = torch.reciprocal(se.stddev[:, 0, :]).contiguous()
    degree_gain = (
        se.adam_degree_gain_raw.to(torch.float32).contiguous()
        if se.adam_degree_gain_raw is not None
        else torch.empty(0, dtype=torch.float32, device=se.mean.device)
    )
    from torch.fx.experimental.proxy_tensor import (
        disable_proxy_modes_tracing,
    )

    if concat:
        fine, stride0, stride1 = desc.concat_grid
        lower = 0.0
        upper = fine * stride0
        table_max = upper + (compress_data.shape[1] - fine) * stride1
    else:
        with disable_proxy_modes_tracing():
            lower, upper, table_max, stride0, stride1 = compress_table_segments(desc)

    from deepmd.kernels.cuda.graph_fitting import (
        fitting_operator_arguments,
        node_tile,
    )

    # Force-assembly route (P3.9): the fold of P1.2 or the dual-CSR gather
    # of the legacy chain, resolved per evaluation from the per-device route
    # table and the dispatch rules (see _resolve_force_route). Resolved with
    # proxy tracing disabled so the export bakes the choice as a constant
    # branch, like the compress-info scalars.
    from torch.fx.experimental.proxy_tensor import (
        disable_proxy_modes_tracing,
    )

    if concat or getattr(se, "_apumd_enable", False):
        route = "fold"
    else:
        with disable_proxy_modes_tracing():
            route = _resolve_force_route(graph, do_atomic_virial)
    # Single fused operator (P1.3): prologue (zeroed fixed-point
    # accumulators) -> compress forward -> fused fitting (energy and
    # cotangent per node tile, the cotangent overwriting the descriptor) ->
    # compress backward with the fixed-point force fold (destination force
    # registers, source int64 force/virial atomics) -> fp64 epilogue with a
    # fixed-grid deterministic frame
    # reduction. One custom op replaces the whole chain, which removes the
    # inter-operator glue of the export and leaves a single graph node for a
    # future GraphReplay consumer.
    #
    # The fitting pass of each tile runs the fused panel kernel of P2.1
    # where the device and the run admit it (bitwise the per-layer SIMT
    # path); its route follows the fitting-route table measured at freeze
    # time on the deployment device, a literal of the frozen program, and
    # falls back to the dispatch rules on any other device.
    if single_op_available() and route == "fold":
        network = fitting_operator_arguments(fit)
        if width != ng:
            from dataclasses import replace as _replace

            network = _replace(
                network,
                weights=[
                    padded_first_fitting_weight(
                        network.weights[0],
                        ng,
                        width,
                        int(se.axis_neuron),
                        bool(desc.concat_output_tebd),
                    ),
                    *list(network.weights[1:]),
                ],
            )
        operator = (
            torch.ops.deepmd.dpa1_canonical_energy_force_concat
            if concat
            else torch.ops.deepmd.dpa1_canonical_energy_force
        )
        pad_moment: list = []
        if getattr(se, "_apumd_pad_slots", False):
            # The empty neighbor slots of the TF backend: the per-type row
            # goes in as a constant of the frozen program. An operator of
            # its own keeps every package frozen before it on the old one.
            if not pad_op_available():
                raise ValueError(
                    "the empty neighbor slots of the TF backend need the "
                    "dpa1_canonical_energy_force_pad operator: load a kernel "
                    "library that carries it"
                )
            operator = torch.ops.deepmd.dpa1_canonical_energy_force_pad
            pad_moment = [_apumd_pad_moment_table(desc, width, ng, gate_table.shape[0])]
        energy, atom_energy, force, virial, atom_virial = operator(
            graph.edge_vec,
            source,
            graph.destination_row_ptr,
            atype,
            type_embedding,
            se.mean[:, 0, :].contiguous(),
            inverse_stddev,
            degree_gain,
            compress_data,
            gate_table,
            _descriptor_type_mode(desc),
            int(desc.concat_output_tebd),
            0 if concat else int(se.smooth),
            int(se.axis_neuron),
            lower,
            upper,
            table_max,
            stride0,
            stride1,
            float(se.rcut),
            float(se.rcut_smth),
            float(se.env_protection),
            float(se.nnei),
            (int(se.lmax) + 1) ** 2,
            network.weights,
            network.biases,
            network.residuals,
            network.head_weight,
            network.head_bias,
            atom_bias.to(torch.float64).contiguous(),
            network.activation,
            ownership.to(torch.float64).reshape(-1).contiguous(),
            graph.n_node,
            node_tile(),
            do_atomic_virial,
            _fitting_route_table(),
            *pad_moment,
        )
        return energy, atom_energy, force, virial, atom_virial

    descriptor, _rotation, moment = torch.ops.deepmd.dpa1_canonical_compress(
        graph.edge_vec,
        source,
        graph.destination_row_ptr,
        atype,
        type_embedding,
        se.mean[:, 0, :].contiguous(),
        inverse_stddev,
        degree_gain,
        compress_data,
        gate_table,
        _descriptor_type_mode(desc),
        int(desc.concat_output_tebd),
        0,
        int(se.smooth),
        int(se.axis_neuron),
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        float(se.rcut),
        float(se.rcut_smth),
        float(se.env_protection),
        float(se.nnei),
        (int(se.lmax) + 1) ** 2,
    )

    from deepmd.kernels.cuda.graph_fitting import (
        energy_and_input_gradient,
    )

    # Energy and descriptor cotangent in one tiled pass (P1.1): inference
    # knows the head cotangent (the ownership mask) before the forward runs,
    # so ``graph_fitting_energy_gradient`` walks node tiles whose
    # pre-activations retire at tile scale instead of system scale, and
    # overwrites the descriptor with its cotangent in place. This replaces
    # the separate ``graph_fitting`` + ``graph_fitting_backward`` pair and
    # its node-scale saved/dh/dh_next buffers.
    atom_energy_raw, descriptor_gradient = energy_and_input_gradient(
        fit,
        descriptor,
        atype,
        ownership,
        atom_bias,
        first_weight=(
            padded_first_fitting_weight(
                fitting_operator_arguments(fit).weights[0],
                ng,
                width,
                int(se.axis_neuron),
                bool(desc.concat_output_tebd),
            )
            if width != ng
            else None
        ),
    )
    energy_seed = ownership[:, None].to(atom_energy_raw.dtype)
    atom_energy = atom_energy_raw * energy_seed
    energy = frame_scalar_sum(atom_energy, graph.n_node)
    if route == "gather":
        # Dual-CSR gather (P3.9): the compress backward writes one analytic
        # edge gradient and ``canonical_edge_force_virial`` reduces it over
        # the destination and source CSRs. Cheaper than the fold on a
        # throughput-sized run, at the price of the per-edge gradient
        # tensor; the per-atom virial is source-attributed, which is why a
        # per-atom-virial request never routes here.
        edge_gradient = torch.ops.deepmd.dpa1_canonical_compress_backward(
            descriptor_gradient,
            None,
            moment,
            graph.edge_vec,
            source,
            graph.destination_row_ptr,
            atype,
            se.mean[:, 0, :].contiguous(),
            inverse_stddev,
            degree_gain,
            compress_data,
            gate_table,
            _descriptor_type_mode(desc),
            int(se.smooth),
            int(se.axis_neuron),
            lower,
            upper,
            table_max,
            stride0,
            stride1,
            float(se.rcut),
            float(se.rcut_smth),
            float(se.env_protection),
            float(se.nnei),
        )
        force, atom_virial, virial, _ = torch.ops.deepmd.canonical_edge_force_virial(
            edge_gradient,
            graph.edge_vec,
            graph.destination_row_ptr,
            graph.source_row_ptr,
            graph.source_order,
            graph.n_node,
            graph.edge_vec.new_empty(0),
            atype.shape[0],
            do_atomic_virial,
        )
        return energy, atom_energy, force, virial, atom_virial
    # Fixed-point force fold (P1.2): the compress backward accumulates force
    # and source-attributed per-node virial directly in 2^32 fixed point. No
    # per-edge gradient tensor is materialized and no source CSR is walked;
    # the integer atomics are deterministic by source node. The frame
    # virial is unchanged, while atom virial now matches the dense and
    # canonical gather convention.
    force, virial, atom_virial = torch.ops.deepmd.dpa1_canonical_force_virial(
        descriptor_gradient,
        moment,
        graph.edge_vec,
        source,
        graph.destination_row_ptr,
        atype,
        se.mean[:, 0, :].contiguous(),
        inverse_stddev,
        degree_gain,
        compress_data,
        gate_table,
        _descriptor_type_mode(desc),
        int(se.smooth),
        int(se.axis_neuron),
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        float(se.rcut),
        float(se.rcut_smth),
        float(se.env_protection),
        float(se.nnei),
        graph.n_node,
        do_atomic_virial,
    )
    return energy, atom_energy, force, virial, atom_virial
