# SPDX-License-Identifier: LGPL-3.0-or-later
"""ZBL switch operators for compact canonical compressed DP+ZBL deployment."""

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
    "dpzbl_canonical_eligible",
    "dpzbl_canonical_energy_force",
    "ensure_registered",
    "op_available",
]

_cpu_library: torch.library.Library | None = None


def op_available() -> bool:
    """Return whether both ZBL switch operators are loaded."""
    prepare = getattr(torch.ops.deepmd, "zbl_switch_prepare", None)
    force = getattr(torch.ops.deepmd, "zbl_switch_force", None)
    return isinstance(prepare, torch._ops.OpOverloadPacket) and isinstance(
        force, torch._ops.OpOverloadPacket
    )


def _prepare_fake(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    table_info: torch.Tensor,
    table_data: torch.Tensor,
    ownership: torch.Tensor,
    smin_alpha: float,
    sw_rmin: float,
    sw_rmax: float,
    rcut: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        source,
        destination_row_ptr,
        table_info,
        table_data,
        ownership,
        smin_alpha,
        sw_rmin,
        sw_rmax,
        rcut,
    )
    column = edge_vec.new_empty(atype.shape[0], 1, dtype=torch.float64)
    return column, column.clone(), column.clone()


def _force_fake(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    table_info: torch.Tensor,
    table_data: torch.Tensor,
    dp_seed: torch.Tensor,
    zbl_seed: torch.Tensor,
    zbl_energy: torch.Tensor,
    dp_atom_energy: torch.Tensor,
    smin_alpha: float,
    sw_rmin: float,
    sw_rmax: float,
    rcut: float,
    n_node: torch.Tensor,
    want_atom_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        source,
        destination_row_ptr,
        table_info,
        table_data,
        dp_seed,
        zbl_seed,
        zbl_energy,
        dp_atom_energy,
        smin_alpha,
        sw_rmin,
        sw_rmax,
        rcut,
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


def _row_nodes(destination_row_ptr: torch.Tensor) -> torch.Tensor:
    """Destination node of every edge of a destination-major CSR."""
    counts = destination_row_ptr[1:] - destination_row_ptr[:-1]
    return torch.repeat_interleave(
        torch.arange(counts.shape[0], dtype=torch.int64, device=counts.device),
        counts,
        output_size=int(destination_row_ptr[-1]),
    )


def _switch_seeds(
    vec: torch.Tensor,
    destination: torch.Tensor,
    source: torch.Tensor,
    atype: torch.Tensor,
    table_info: torch.Tensor,
    table_data: torch.Tensor,
    smin_alpha: float,
    sw_rmin: float,
    sw_rmax: float,
    rcut: float,
    own: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Seeds and tabulated energy of every node, under autograd.

    The energy whose gradient the force operator returns is the sum of the
    two switched terms, the weight of each differentiated through the edge
    vectors.
    """
    rr = torch.linalg.vector_norm(vec, dim=-1)
    node_count = atype.shape[0]
    weight = torch.exp(-rr / smin_alpha)
    zeros = torch.zeros(node_count, dtype=vec.dtype)
    # Out of place: every sum starts from its own zeros.
    numerator = zeros.index_add(0, destination, rr * weight)
    denominator = zeros.index_add(0, destination, weight)
    # A node without an edge keeps the full weight of the learned model.
    isolated = denominator == 0
    safe = torch.where(isolated, torch.ones_like(denominator), denominator)
    sigma = torch.where(isolated, zeros, numerator / safe)
    u = (sigma - sw_rmin) / (sw_rmax - sw_rmin)
    u2 = u * u
    u3 = u2 * u
    smooth = -6.0 * u2 * u3 + 15.0 * u3 * u - 10.0 * u3 + 1.0
    coef = torch.where(
        sigma < sw_rmin,
        torch.ones_like(sigma),
        torch.where(sigma < sw_rmax, smooth, zeros),
    )
    coef = torch.where(isolated, zeros, coef)
    nspline = table_data.shape[2]
    rmin = table_info[0]
    hh = table_info[1]
    uu = (rr - rmin) / hh
    index = torch.trunc(uu).to(torch.int64).clamp_(0, nspline - 1)
    t = uu - index
    coefficient = table_data[atype[destination], atype[source], index]
    pair = (
        (coefficient[:, 0] * t + coefficient[:, 1]) * t + coefficient[:, 2]
    ) * t + coefficient[:, 3]
    keep = (rr < rcut) & (rr < rmin + nspline * hh)
    energy = zeros.index_add(
        0, destination, torch.where(keep, 0.5 * pair, torch.zeros_like(pair))
    )
    return own * (1.0 - coef), own * coef, energy


def _cpu_prepare(*args: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The seeds as values: the operators carry no autograd tape, like the kernel."""
    (
        edge_vec,
        source,
        destination_row_ptr,
        atype,
        table_info,
        table_data,
        ownership,
        smin_alpha,
        sw_rmin,
        sw_rmax,
        rcut,
    ) = args
    # A column per node, the shape of the kernel and of the fake tensor.
    return tuple(
        column.detach().reshape(-1, 1)
        for column in _switch_seeds(
            edge_vec.to(torch.float64),
            _row_nodes(destination_row_ptr),
            source.to(torch.int64),
            atype,
            table_info,
            table_data,
            smin_alpha,
            sw_rmin,
            sw_rmax,
            rcut,
            ownership.to(torch.float64),
        )
    )


def _cpu_force(*args: Any) -> tuple[torch.Tensor, ...]:
    """The switched force through autograd, the CPU reference of the kernel."""
    (
        edge_vec,
        source,
        destination_row_ptr,
        atype,
        table_info,
        table_data,
        dp_seed,
        zbl_seed,
        zbl_energy,
        dp_atom_energy,
        smin_alpha,
        sw_rmin,
        sw_rmax,
        rcut,
        n_node,
        want_atom_virial,
    ) = args
    node_count = atype.shape[0]
    frame_count = n_node.shape[0]
    vec = edge_vec.to(torch.float64).detach().requires_grad_(True)
    destination = _row_nodes(destination_row_ptr)
    index = source.to(torch.int64)
    seed = dp_seed.reshape(-1)
    # Both seeds vanish together on a halo node.
    own = ((seed + zbl_seed.reshape(-1)) > 0).to(vec.dtype)
    # The learned operator carries own (1 - c) E_dp at a frozen weight; its
    # atomic energy recovers the raw learned energy behind it.
    positive = seed > 0
    learned = torch.where(
        positive,
        dp_atom_energy.reshape(-1) / torch.where(positive, seed, torch.ones_like(seed)),
        torch.zeros_like(seed),
    )
    with torch.enable_grad():
        dp_weight, zbl_weight, tabulated = _switch_seeds(
            vec,
            destination,
            index,
            atype,
            table_info,
            table_data,
            smin_alpha,
            sw_rmin,
            sw_rmax,
            rcut,
            own,
        )
        # The tabulated energy of a node is differentiated through its edges.
        # The energy argument of the node stands for its whole tabulated term,
        # the bias of the tabulated child included: what it adds beyond the
        # table is a constant under the switch weight.
        tabulated = tabulated + (zbl_energy.reshape(-1) - tabulated).detach()
        total = (dp_weight * learned).sum() + (zbl_weight * tabulated).sum()
        gradient = torch.autograd.grad(total, vec, allow_unused=True)[0]
    if gradient is None:
        gradient = torch.zeros_like(vec)
    force = (
        torch.zeros(node_count, 3, dtype=vec.dtype)
        .index_add(0, destination, gradient)
        .index_add(0, index, -gradient)
    )
    # The per-node virial is source-attributed, as on the dense and graph routes.
    terms = (-gradient[:, :, None] * vec.detach()[:, None, :]).reshape(-1, 9)
    node_virial = torch.zeros(node_count, 9, dtype=vec.dtype).index_add(0, index, terms)
    frame = torch.repeat_interleave(
        torch.arange(frame_count, dtype=torch.int64), n_node.to(torch.int64)
    )
    atom_energy = zbl_seed.reshape(-1) * zbl_energy.reshape(-1)
    zeros = torch.zeros(frame_count, dtype=vec.dtype)
    return (
        zeros.index_add(0, frame, atom_energy)[:, None],
        atom_energy[:, None],
        force,
        torch.zeros(frame_count, 9, dtype=vec.dtype).index_add(0, frame, node_virial),
        node_virial if want_atom_virial else vec.new_empty(0, 9),
    )


def ensure_registered() -> None:
    """Register fake and CPU implementations for the ZBL switch operators."""
    global _cpu_library
    if _cpu_library is not None or not op_available():
        return
    torch.library.register_fake("deepmd::zbl_switch_prepare")(_prepare_fake)
    torch.library.register_fake("deepmd::zbl_switch_force")(_force_fake)
    _cpu_library = torch.library.Library("deepmd", "IMPL")
    _cpu_library.impl("zbl_switch_prepare", _cpu_prepare, "CPU")
    _cpu_library.impl("zbl_switch_force", _cpu_force, "CPU")


def _parts(atomic_model: Any) -> tuple[Any, Any] | None:
    """The learned and the tabulated child of a DP+ZBL composition."""
    from deepmd.dpmodel.atomic_model.dp_atomic_model import (
        DPAtomicModel,
    )
    from deepmd.dpmodel.atomic_model.pairtab_atomic_model import (
        PairTabAtomicModel,
    )

    models = getattr(atomic_model, "models", None)
    if models is None or len(models) != 2:
        return None
    learned, pair = models
    if not isinstance(learned, DPAtomicModel) or not isinstance(
        pair, PairTabAtomicModel
    ):
        return None
    return learned, pair


def dpzbl_canonical_eligible(model: Any) -> bool:
    """Return whether the fused DPA1 operator with the ZBL switch serves a model.

    The model must be a DP+ZBL composition without exclusions, on the parent
    type map, whose learned child the fused DPA1 operator serves (see
    :func:`deepmd.kernels.cuda.dpa1.canonical.canonical_model_eligible`).
    """
    import types

    from deepmd.dpmodel.atomic_model.linear_atomic_model import (
        DPZBLLinearEnergyAtomicModel,
    )
    from deepmd.kernels.cuda.dpa1.canonical import (
        canonical_model_eligible,
    )

    atomic_model = getattr(model, "atomic_model", None)
    if not isinstance(atomic_model, DPZBLLinearEnergyAtomicModel):
        return False
    if not atomic_model._graph_mapping_is_identity:
        return False
    if (
        atomic_model.pair_excl is not None
        or atomic_model.atom_excl is not None
        or not op_available()
    ):
        return False
    parts = _parts(atomic_model)
    if parts is None:
        return False
    learned, pair = parts
    if (
        learned.has_long_range()
        or learned.pair_excl is not None
        or learned.atom_excl is not None
        or pair.pair_excl is not None
        or pair.atom_excl is not None
    ):
        return False
    return canonical_model_eligible(types.SimpleNamespace(atomic_model=learned))


def _table(value: Any, reference: torch.Tensor) -> torch.Tensor:
    """The pair table of the model on the device of the graph.

    A numpy table becomes a constant of the traced program; a tensor passes
    through.
    """
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    return value.to(device=reference.device, dtype=torch.float64).contiguous()


def _typed_bias(
    bias: Any, atype: torch.Tensor, reference: torch.Tensor
) -> torch.Tensor:
    """Per-type output bias ``(1, ntypes, 1)``, gathered on the node types."""
    if not isinstance(bias, torch.Tensor):
        bias = torch.as_tensor(bias)
    return bias.reshape(-1).to(device=reference.device, dtype=torch.float64)[atype]


def _frame_of_node(n_node: torch.Tensor, node_count: int) -> torch.Tensor:
    """Frame index of every node, from the cumulative frame sizes.

    ``torch.bucketize`` keeps the index a device tensor whose shape derives
    from the inputs, so a traced program carries no host synchronization.
    """
    boundaries = torch.cumsum(n_node.to(torch.int64), dim=0)
    return torch.bucketize(
        torch.arange(node_count, dtype=torch.int64, device=n_node.device),
        boundaries,
        right=True,
    )


def dpzbl_canonical_energy_force(
    atomic_model: Any,
    learned: Any,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    type_embedding: torch.Tensor,
    ownership: torch.Tensor,
    atom_bias: torch.Tensor,
    do_atomic_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate a compressed DP+ZBL model from a compact canonical edge stream.

    The fused DPA1 operator evaluates the learned term at the frozen ZBL
    weight of every node; the ZBL switch operators add the tabulated energy,
    the pair force and the gradient of the switch on the same edge stream.
    The output statistics follow the dense route: a child carries its own
    ones inside its term, the composition adds its own to the switched sum,
    unswitched.

    Parameters
    ----------
    atomic_model
        The DP+ZBL composition.
    learned
        Its descriptor-fitting child.
    graph
        Compact destination-major graph.
    atype
        Flat node atom types with shape ``(N,)``, int64.
    type_embedding
        Type embedding table.
    ownership
        Energy-contributing node mask with shape ``(N,)``.
    atom_bias
        Output statistics of the learned child alone: its fitting bias and
        its own output bias. The learned operator multiplies them with the
        learned weight, as the dense route does.
    do_atomic_virial
        Whether to return the per-node virial.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        Frame energy, atom energy, force, frame virial, and atom virial.
    """
    from deepmd.kernels.cuda.dpa1.canonical import (
        dpa1_canonical_compress_energy_force,
    )
    from deepmd.pt_expt.utils.canonical_graph import (
        canonical_index_words,
    )

    ensure_registered()
    pair = _parts(atomic_model)[1]
    edge_vec = graph.edge_vec
    # The same index words the learned operator reads.
    source = canonical_index_words(graph.source).reshape(-1)
    table_info = _table(pair.tab_info, edge_vec)[:2]
    table_data = _table(pair.tab_data, edge_vec)
    smin_alpha = float(atomic_model.smin_alpha)
    sw_rmin = float(atomic_model.sw_rmin)
    sw_rmax = float(atomic_model.sw_rmax)
    rcut = float(pair.rcut)
    dp_seed, zbl_seed, zbl_energy = torch.ops.deepmd.zbl_switch_prepare(
        edge_vec,
        source,
        graph.destination_row_ptr,
        atype,
        table_info,
        table_data,
        ownership.to(torch.bool).contiguous(),
        smin_alpha,
        sw_rmin,
        sw_rmax,
        rcut,
    )
    # A halo node owns no energy: its seeds are zero, and so are its biases.
    own = (dp_seed[:, 0] + zbl_seed[:, 0] > 0).to(torch.float64)
    # The statistics of the tabulated child ride its own term: the force
    # operator switches them with the tabulated energy, gradient included.
    zbl_energy = (
        zbl_energy + own[:, None] * _typed_bias(pair.out_bias, atype, edge_vec)[:, None]
    )
    energy, atom_energy, force, virial, atom_virial = (
        dpa1_canonical_compress_energy_force(
            learned.descriptor,
            learned.fitting_net,
            graph,
            atype,
            type_embedding,
            dp_seed.reshape(-1),
            atom_bias,
            do_atomic_virial,
        )
    )
    zbl = torch.ops.deepmd.zbl_switch_force(
        edge_vec,
        source,
        graph.destination_row_ptr,
        atype,
        table_info,
        table_data,
        dp_seed,
        zbl_seed,
        zbl_energy,
        atom_energy,
        smin_alpha,
        sw_rmin,
        sw_rmax,
        rcut,
        graph.n_node,
        do_atomic_virial,
    )
    # The statistics of the composition weight nothing: they are added to
    # the switched sum of every owned node.
    composition_bias = own * _typed_bias(atomic_model.out_bias, atype, edge_vec)
    composition_energy = torch.zeros(
        (graph.n_node.shape[0], 1), dtype=torch.float64, device=edge_vec.device
    ).index_add(
        0,
        _frame_of_node(graph.n_node, atype.shape[0]),
        composition_bias[:, None],
    )
    if do_atomic_virial:
        return (
            energy + zbl[0] + composition_energy,
            atom_energy + zbl[1] + composition_bias[:, None],
            force + zbl[2],
            virial + zbl[3],
            atom_virial + zbl[4],
        )
    return (
        energy + zbl[0] + composition_energy,
        atom_energy + zbl[1] + composition_bias[:, None],
        force + zbl[2],
        virial + zbl[3],
        atom_virial,
    )
