# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bindings for the fused DPA1 compressed graph-lower descriptor operator.

The CUDA operator ``deepmd::dpa1_graph_compress`` (see
``source/op/pt/dpa1_graph_compress.cu``) evaluates the geo-compressed,
attention-free strip descriptor from the flat edge stream -- environment matrix,
quintic spline table lookup of the geometric embedding, the precomputed strip
type-pair gate, moment reduction and the ``G^T G`` contraction -- in two mega
kernels (forward and backward). This module mirrors
:mod:`.graph_descriptor` for the compressed path:

* **Fake (meta) implementations** for ``make_fx`` / ``torch.export``.
* **A registered backward** routing to ``deepmd::dpa1_graph_compress_backward``.
* **CPU reference implementations** for the freeze pipeline's trace-time
  sample evaluation.

The ``gate_table`` argument carries the precomputed strip type-pair embedding
(:attr:`DescrptDPA1.type_embd_data`); ``compress_data`` / ``compress_info`` hold
the quintic spline coefficients and segment metadata of the tabulated geometric
net.
"""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa1 import (
    apply_apumd_gr2d,
    build_dpa1_degree_weights,
    build_dpa1_moment_basis,
)
from deepmd.kernels.cuda.dpa1.small_table import (
    compress_table_segments,
    decode_table_for_reference,
    resolve_compress_table,
    resolve_radial_table,
)

__all__ = [
    "dpa1_graph_compress",
    "dpa1_graph_compress_energy_force",
    "ef_op_available",
    "ensure_registered",
    "low_rank_radial_analysis",
    "low_rank_radial_table",
    "mega_eligible",
    "op_available",
]

# Instantiated table widths in dpa1_graph_compress.cu; each divides the 256
# threads per block, so the moment walk splits channels evenly. An arbitrary
# ``ng`` is served by the smallest width that is at ``ng``, zero-padding
# the spline table and the type-pair gate so the extra channels contribute
# nothing, and slicing them off the descriptor.
_KERNEL_WIDTHS = (8, 16, 32, 64, 128, 256)

# A low-rank radial basis is adopted when it reproduces every channel of the
# geometric embedding table and its radial derivative at the table knots to
# this fraction of their largest magnitudes, below the single-precision
# rounding of the stored coefficients -- the DPA4C criterion (its
# ``_LOW_RANK_TOLERANCE``).
_LOW_RANK_TOLERANCE = 1.0e-8

# Length in angstrom over which the radial derivatives enter the fit of the
# basis, so that a channel value and its change over this length weigh alike
# (the DPA4C ``_LOW_RANK_SLOPE_LENGTH``).
_LOW_RANK_SLOPE_LENGTH = 1.0

# Default width of the low-rank expansion. The DPA1 moments are linear in
# the channel values -- moment = sum_e basis_e (x) g_c(r_e) gate -- so a
# basis shared by every channel serves every scan, folded, slotted or
# pairwise; a freeze-time analysis may lower it when the criterion passes
# with fewer functions.
DEFAULT_LOW_RANK_BASIS = 32


def _bucket_width(ng: int) -> int:
    """Smallest instantiated kernel width that holds ``ng`` channels."""
    for w in _KERNEL_WIDTHS:
        if w >= ng:
            return w
    raise ValueError(
        f"dpa1_graph_compress: ng={ng} exceeds the maximum table width "
        f"{_KERNEL_WIDTHS[-1]}"
    )


def _radial_knot_data(table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Knot values and slopes of the quintic table ``(S, 6 * W)``.

    Each segment is a quintic Hermite with the quartet+pair layout
    ``[c0..c3 | c4, c5]`` per channel: the value at the segment's left knot
    is ``c0`` and the slope there ``c1``, whatever the segment's stride, so
    the knots follow from the coefficients without re-evaluating the
    geometric net.
    """
    width = table.shape[1] // 6
    segments = table.reshape(-1, width, 6).to(torch.float64)
    return segments[:, :, 0], segments[:, :, 1]


def low_rank_radial_analysis(
    table: torch.Tensor,
    basis: int | None = None,
) -> dict[str, Any]:
    """SVD low-rank analysis of the tabulated geometric embedding (P2b.5).

    The DPA1 moments are linear in the channel values -- the row scan
    accumulates ``basis_e (x) g_c(r_e) gate`` -- so a scan may accumulate the
    moments of ``K`` basis functions (fixed linear combinations of the
    channels) and expand them into channel moments once per node, reading
    ``6 * K`` spline coefficients per segment instead of ``6 * W``. The
    basis is the leading right singular subspace of the matrix that stacks
    the knot values and the knot slopes (over
    ``_LOW_RANK_SLOPE_LENGTH``) of the channels scaled by their largest
    magnitudes, following the DPA4C ``build_low_rank_table``.

    The basis is *adopted* only when it reproduces, in fp64 and at every
    knot, every channel and its radial derivative to
    ``_LOW_RANK_TOLERANCE`` of the channel's largest magnitude -- below the
    fp32 rounding of the stored coefficients, so the basis adds no error of
    its own to the knot data the check covers. Because the tolerance sits
    below that rounding, a table already rounded to fp32 cannot certify a
    basis: the honest answer for such data is rejection, and the analysis is
    meant for the freeze, where the knot data before the storage cast is at
    hand. A table with no more knots than the basis has functions spans any
    channels and is not adopted, and so is one whose knot data is not
    finite.

    Parameters
    ----------
    table
        The quintic spline coefficients with shape ``(S, 6 * W)`` fp32 --
        ``DescrptDPA1.compress_data[0]``.
    basis
        Width ``K`` of the expansion; ``None`` takes
        ``DEFAULT_LOW_RANK_BASIS``.

    Returns
    -------
    dict[str, Any]
        ``adopted``; ``basis`` and ``width``; the worst relative value and
        slope reproduction errors; the storage the direct table and the
        low-rank one (basis table plus expansion) would take.
    """
    if table.dim() != 2 or table.shape[1] % 6:
        raise ValueError(
            f"low_rank_radial_analysis: table must be (S, 6*W), got "
            f"{tuple(table.shape)}"
        )
    width = table.shape[1] // 6
    rank = DEFAULT_LOW_RANK_BASIS if basis is None else int(basis)
    rank = min(rank, width)
    direct_bytes = int(table.numel() * table.element_size())
    values, slopes = _radial_knot_data(table)
    tiny = torch.finfo(torch.float64).tiny
    value_scale = values.abs().amax(0).clamp_min(tiny)
    samples = torch.cat(
        [values / value_scale, slopes * _LOW_RANK_SLOPE_LENGTH / value_scale],
        dim=0,
    )
    report: dict[str, Any] = {
        "adopted": False,
        "basis": rank,
        "width": width,
        "value_error": float("inf"),
        "slope_error": float("inf"),
        "direct_bytes": direct_bytes,
        "low_rank_bytes": direct_bytes,
        "reason": "not-computed",
    }
    if samples.shape[0] <= rank or not bool(torch.isfinite(samples).all()):
        report["reason"] = (
            "table has no more knots than the basis has functions"
            if samples.shape[0] <= rank
            else "knot data is not finite"
        )
        return report
    if rank >= width:
        # A basis with a function per channel spans every table and saves
        # nothing; the criterion would hold trivially.
        report["reason"] = "basis covers every channel (no saving)"
        return report
    subspace = _low_rank_subspace(samples, rank)
    basis_values = (values / value_scale) @ subspace
    basis_slopes = (slopes / value_scale) @ subspace
    expansion = (value_scale[:, None] * subspace).T  # (K, W)
    value_error = float(
        (basis_values @ expansion - values).abs().amax(0).div(value_scale).max()
    )
    slope_error = float(
        (basis_slopes @ expansion - slopes).abs().amax(0).div(value_scale).max()
    )
    knots = table.shape[0]
    low_rank_bytes = int((knots * 6 * rank + rank * width) * 4)
    report.update(
        value_error=value_error,
        slope_error=slope_error,
        low_rank_bytes=low_rank_bytes,
    )
    report["adopted"] = bool(
        value_error <= _LOW_RANK_TOLERANCE and slope_error <= _LOW_RANK_TOLERANCE
    )
    report["reason"] = "criterion" if report["adopted"] else "errors-above-tolerance"
    return report


def _low_rank_subspace(samples: torch.Tensor, rank: int) -> torch.Tensor:
    """Leading right singular subspace ``(W, K)`` in increasing singular order."""
    _, _, right = torch.linalg.svd(samples, full_matrices=False)
    # Rows of ``right`` follow decreasing singular values; the flip stores
    # the basis in increasing order, so an expansion sums the smallest
    # contributions first (the DPA4C storage order).
    return right[:rank].flip(0).T


def low_rank_radial_table(
    table: torch.Tensor,
    basis: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the low-rank radial artifacts of ``table`` (P2b.5).

    A basis function is a fixed linear combination of the channels, so its
    quintic coefficients -- value and slope at the knots and the four inner
    coefficients alike -- are the same combination of the channels'
    coefficients: the projection is exact and the basis table keeps the
    layout, knots and strides of the direct one at ``6 * K`` coefficients
    per segment. The expansion matrix ``(K, W)`` maps basis functions to
    channels. Both tensors are fp32 and contiguous, ready for a kernel-side
    low-rank read mode; whether to use them is
    :func:`low_rank_radial_analysis`'s decision (the deployed artifacts keep
    the direct table until the kernel grows that mode).
    """
    width = table.shape[1] // 6
    values, slopes = _radial_knot_data(table)
    tiny = torch.finfo(torch.float64).tiny
    value_scale = values.abs().amax(0).clamp_min(tiny)
    samples = torch.cat(
        [values / value_scale, slopes * _LOW_RANK_SLOPE_LENGTH / value_scale],
        dim=0,
    )
    rank = DEFAULT_LOW_RANK_BASIS if basis is None else int(basis)
    rank = min(rank, width, samples.shape[0] - 1)
    if rank <= 0:
        empty = table.new_empty(0)
        return empty, table.new_empty(0)
    subspace = _low_rank_subspace(samples, rank)
    expansion = (value_scale[:, None] * subspace).T.to(torch.float64)
    # A basis function's knot data is the scaled-channel projection: channel
    # c enters with the weight of ``expansion[k, c] / scale_c^2`` (the
    # analysis' ``(values / value_scale) @ subspace``), while a channel
    # re-expands from the functions with ``expansion`` alone -- the pair is
    # asymmetric because the scaling normalizes the channels, not the
    # functions.
    projection = expansion / value_scale[None, :] ** 2
    segments = table.reshape(-1, width, 6).to(torch.float64)
    basis_segments = torch.einsum("kc,scj->skj", projection, segments)
    basis_table = basis_segments.reshape(table.shape[0], rank * 6)
    return (
        basis_table.to(torch.float32).contiguous(),
        expansion.to(torch.float32).contiguous(),
    )


def op_available() -> bool:
    """Whether the C++ ``deepmd::dpa1_graph_compress`` op is loaded."""
    op = getattr(torch.ops.deepmd, "dpa1_graph_compress", None)
    return isinstance(op, torch._ops.OpOverloadPacket)


def ef_op_available() -> bool:
    """Whether all operators required by the fused inference assembly are loaded."""
    return (
        op_available()
        and isinstance(
            getattr(torch.ops.deepmd, "graph_fitting", None),
            torch._ops.OpOverloadPacket,
        )
        and isinstance(
            getattr(torch.ops.deepmd, "edge_force_virial", None),
            torch._ops.OpOverloadPacket,
        )
    )


def mega_eligible(desc: Any) -> bool:
    """Whether ``desc`` can use the fused energy-force mega operator.

    The mega operator feeds the tabulated descriptor straight into the
    energy fitting. A non-bucket ``ng`` runs at the next instantiated kernel
    width with the spline table and type-pair gate zero-padded (P3.2): the
    padding channels are identically zero, and the first fitting weight is
    zero-padded to match, so the padding adds nothing the contraction sees.
    Any ``ng`` the kernels bucket (up to 256 channels) is eligible.
    """
    ng = int(desc.se_atten.neuron[-1])
    try:
        _bucket_width(ng)
    except ValueError:
        return False
    return True


#: Gate value whose row marks an excluded type pair (P3.3); the kernels
#: treat such a pair's embedding and its derivatives as identically zero.
EXCLUDED_GATE = -1.0


def excluded_gate_table(gate_table: torch.Tensor, desc: Any) -> torch.Tensor:
    """The type-pair gate with excluded pairs folded in (P3.3).

    The eager descriptor excludes a type pair by zeroing its environment
    rows; the kernels reach the same zero contribution through the gate:
    the freeze writes ``EXCLUDED_GATE`` into every channel of an excluded
    pair's gate row (both directions, as the eager mask is symmetric), and
    a scan treats the pair's embedding -- value and derivatives -- as
    identically zero. Descriptors without ``exclude_types`` keep their
    table untouched.
    """
    exclude_types = getattr(desc.se_atten, "exclude_types", None) or []
    if not exclude_types:
        return gate_table
    table = gate_table.clone()
    one_side = bool(int(desc.se_atten.type_one_side))
    ntypes = table.shape[0] if one_side else round(table.shape[0] ** 0.5)
    for pair in exclude_types:
        t0, t1 = int(pair[0]), int(pair[1])
        for center, neighbor in ((t0, t1), (t1, t0)):
            row = center if one_side else center * ntypes + neighbor
            table[row] = EXCLUDED_GATE
    return table.contiguous()


def padded_compress_tables(
    desc: Any,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """The compress artifacts padded to an instantiated kernel width (P3.2).

    Returns the spline table and the type-pair gate padded with zero
    channels to ``_bucket_width(ng)``, the padded width and the logical
    ``ng``. The padding channels evaluate to a zero embedding whatever the
    gate says, so their moments, descriptor rows and fitting contributions
    are identically zero. Excluded type pairs fold into the gate first
    (P3.3). Under the S1 route (``DP_TABLE_SMALL`` on a descriptor that
    carries small-table data, see :mod:`.small_table`) the returned table is
    the packed uint8 small table and the zero padding adds its 16-byte
    channel words instead.
    """
    se = desc.se_atten
    ng = int(se.neuron[-1])
    width = _bucket_width(ng)
    compress_data = resolve_radial_table(desc)
    gate_table = excluded_gate_table(desc.type_embd_data.contiguous(), desc)
    if width != ng:
        pad = width - ng
        word = 16 if compress_data.dtype == torch.uint8 else 6
        compress_data = torch.nn.functional.pad(compress_data, (0, pad * word))
        gate_table = torch.nn.functional.pad(gate_table, (0, pad))
    return compress_data, gate_table, width, ng


def padded_first_fitting_weight(
    weight: torch.Tensor,
    ng: int,
    width: int,
    axis: int,
    concatenate_type_embedding: bool,
) -> torch.Tensor:
    """Zero-pad the first fitting weight to a bucketed descriptor (P3.2).

    The descriptor layout is channel-major (``channel * axis + j``), so the
    padded channels' rows sit between the real descriptor rows and the
    concatenated type-embedding tail; the zeros they hold add nothing to the
    contraction.
    """
    if width == ng:
        return weight
    pad_rows = (width - ng) * axis
    zeros = weight.new_zeros(pad_rows, weight.shape[1])
    if concatenate_type_embedding:
        return torch.cat(
            [weight[: ng * axis], zeros, weight[ng * axis :]], dim=0
        ).contiguous()
    return torch.cat([weight, zeros], dim=0).contiguous()


# ======================================================================
# Fake (meta) implementations
# ======================================================================
def _forward_fake(
    edge_vec: torch.Tensor,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    destination_order: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    type_embedding: torch.Tensor,
    davg: torch.Tensor,
    inverse_stddev: torch.Tensor,
    degree_gain: torch.Tensor,
    table: torch.Tensor,
    gate_table: torch.Tensor,
    type_one_side: int,
    concat_tebd: int,
    write_rotation: int,
    smooth: int,
    axis: int,
    canonical: bool,
    lower: float,
    upper: float,
    table_max: float,
    stride0: float,
    stride1: float,
    rcut: float,
    rcut_smth: float,
    protection: float,
    nnei: float,
    basis_dim: int,
) -> tuple[torch.Tensor, ...]:
    n_node = atype.shape[0]
    table = decode_table_for_reference(table)
    ng = table.shape[-1] if table.ndim == 4 else table.shape[1] // 6
    _, tebd_dim = type_embedding.shape
    out_dim = ng * axis + (tebd_dim if concat_tebd else 0)
    dev = edge_vec.device
    return (
        torch.empty(n_node, out_dim, dtype=torch.float32, device=dev),
        torch.empty(
            n_node if write_rotation else 0,
            ng,
            3,
            dtype=torch.float32,
            device=dev,
        ),
        torch.empty(n_node, basis_dim, ng, dtype=torch.float32, device=dev),
    )


def _backward_fake(
    d_grrg: torch.Tensor,
    d_rot_mat: torch.Tensor | None,
    gr: torch.Tensor,
    edge_vec: torch.Tensor,
    *args: Any,
) -> torch.Tensor:
    return torch.empty_like(edge_vec)


# ======================================================================
# Autograd bridge
# ======================================================================
def _setup_context(ctx: Any, inputs: tuple, output: tuple) -> None:
    (
        edge_vec,
        edge_index,
        edge_mask,
        destination_order,
        destination_row_ptr,
        atype,
        type_embedding,
        davg,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
        type_one_side,
        concat_tebd,
        _write_rotation,
        smooth,
        axis,
        canonical,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smth,
        protection,
        nnei,
        _basis_dim,
    ) = inputs
    (gr,) = output[2:]
    ctx.save_for_backward(
        gr,
        edge_vec,
        edge_index,
        edge_mask,
        destination_order,
        destination_row_ptr,
        atype,
        davg,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
    )
    ctx.scalars = (
        type_one_side,
        concat_tebd,
        smooth,
        axis,
        canonical,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smth,
        protection,
        nnei,
    )
    ctx.set_materialize_grads(False)


def _backward(
    ctx: Any,
    d_grrg: torch.Tensor,
    d_rot_mat: torch.Tensor | None,
    *d_aux: Any,
) -> tuple:
    (
        gr,
        edge_vec,
        edge_index,
        edge_mask,
        destination_order,
        destination_row_ptr,
        atype,
        davg,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
    ) = ctx.saved_tensors
    (
        type_one_side,
        concat_tebd,
        smooth,
        axis,
        canonical,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smth,
        protection,
        nnei,
    ) = ctx.scalars
    d_edge_vec = torch.ops.deepmd.dpa1_graph_compress_backward(
        d_grrg,
        d_rot_mat,
        gr,
        edge_vec,
        edge_index,
        edge_mask,
        destination_order,
        destination_row_ptr,
        atype,
        davg,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
        type_one_side,
        smooth,
        axis,
        canonical,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smth,
        protection,
        nnei,
    )
    return (d_edge_vec,) + (None,) * 27


# ======================================================================
# CPU reference implementations
# ======================================================================
def _cpu_tabulate_fusion(
    table: torch.Tensor,
    lower: float,
    upper: float,
    table_max: float,
    stride0: float,
    stride1: float,
    em_x: torch.Tensor,
    last_layer_size: int,
    reference: torch.Tensor,
) -> torch.Tensor:
    """Quintic spline table lookup with C1 extrapolation (fp32).

    Parameters
    ----------
    table
        Coefficient table with shape (nspline, last_layer_size * 6).
    lower, upper, table_max, stride0, stride1
        Spline segment bounds and strides (``compress_info`` scalars).
    em_x
        Lookup coordinates with shape (nloc, nnei).
    last_layer_size
        Output width ``ng``.
    reference
        Tensor whose dtype/device define the compute context.

    Returns
    -------
    torch.Tensor
        Tabulated values with shape (nloc, nnei, last_layer_size).
    """
    nloc, nnei = em_x.shape[:2]
    xx = em_x.reshape(nloc, nnei)
    tbl = table.to(device=reference.device, dtype=reference.dtype)

    zeros = torch.zeros(xx.shape, dtype=torch.int64, device=xx.device)
    nspline = tbl.shape[0]
    last_idx = torch.full(xx.shape, nspline - 1, dtype=torch.int64, device=xx.device)
    first_stride = int((upper - lower) / stride0)
    first_stride_value = float(first_stride)

    first_idx = torch.floor((xx - lower) / stride0).to(torch.int64)
    second_idx = first_stride + torch.floor((xx - upper) / stride1).to(torch.int64)
    table_idx = torch.where(
        xx < lower,
        zeros,
        torch.where(
            xx < upper,
            first_idx,
            torch.where(xx < table_max, second_idx, last_idx),
        ),
    )
    table_idx = torch.clamp(table_idx, min=0, max=nspline - 1)

    table_idx_value = table_idx.to(reference.dtype)
    dx_first = xx - (table_idx_value * stride0 + lower)
    dx_second = xx - ((table_idx_value - first_stride_value) * stride1 + upper)
    dx_high = table_max - (
        (last_idx.to(reference.dtype) - first_stride_value) * stride1 + upper
    )
    dx = torch.where(
        xx < lower,
        torch.zeros_like(xx),
        torch.where(
            xx < upper,
            dx_first,
            torch.where(xx < table_max, dx_second, dx_high),
        ),
    )
    extrapolate_delta = torch.where(
        xx < lower,
        xx - lower,
        torch.where(xx >= table_max, xx - table_max, torch.zeros_like(xx)),
    )

    coeff = tbl[table_idx.reshape(-1)]
    coeff = coeff.reshape(nloc, nnei, last_layer_size, 6)
    dx = dx.reshape(nloc, nnei, 1)
    values = (
        coeff[..., 0]
        + (
            coeff[..., 1]
            + (
                coeff[..., 2]
                + (coeff[..., 3] + (coeff[..., 4] + coeff[..., 5] * dx) * dx) * dx
            )
            * dx
        )
        * dx
    )
    values_grad = (
        coeff[..., 1]
        + (
            2 * coeff[..., 2]
            + (3 * coeff[..., 3] + (4 * coeff[..., 4] + 5 * coeff[..., 5] * dx) * dx)
            * dx
        )
        * dx
    )
    extrapolate_delta = extrapolate_delta.reshape(nloc, nnei, 1)
    return values + values_grad * extrapolate_delta


def _cpu_tabulate_se_atten(
    table: torch.Tensor,
    info: tuple[float, float, float, float, float],
    em_x: torch.Tensor,
    em: torch.Tensor,
    two_embed: torch.Tensor,
    last_layer_size: int,
    excluded: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-edge tabulate_fusion_se_atten body returning the moment outer factor.

    Returns ``(E, 4, ng)`` with ``em`` shaped ``(E, 1, 4)``. ``excluded``
    (P3.3) marks ``(E, ng)`` channels whose pair is excluded; their values
    (and, through the autograd reference backward, their derivatives) are
    identically zero.
    """
    values = _cpu_tabulate_fusion(table, *info, em_x, last_layer_size, em)
    values = values * two_embed + values
    if excluded is not None:
        values = torch.where(
            excluded.reshape(values.shape), torch.zeros_like(values), values
        )
    return (em.unsqueeze(-1) * values.unsqueeze(2)).sum(dim=1)


def _cpu_pair_idx(
    edge_index: torch.Tensor,
    atype: torch.Tensor,
    type_one_side: int,
    ntypes: int,
) -> torch.Tensor:
    src, dst = edge_index[0], edge_index[1]
    nei_type, center_type = atype[src], atype[dst]
    if type_one_side == 1:
        return nei_type
    return center_type * ntypes + nei_type


def _cpu_env_and_gg(
    edge_vec: torch.Tensor,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    atype: torch.Tensor,
    gate_table: torch.Tensor,
    davg: torch.Tensor,
    dstd: torch.Tensor,
    table: torch.Tensor,
    info: tuple[float, float, float, float, float],
    type_one_side: int,
    smooth: int,
    ntypes: int,
    ng: int,
    rcut: float,
    rcut_smth: float,
    protection: float,
    basis_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Environment matrix, tabulated geometric net and strip gate (fp32).

    Returns ``(rr, outer)`` where ``outer`` is ``(E, basis_dim, ng)`` before the
    neighbor-axis reduction.
    """
    ev = edge_vec.to(torch.float32)
    src, dst = edge_index[0], edge_index[1]
    center_type = atype[dst]
    length = ev.norm(dim=-1, keepdim=True)
    length = length + (~edge_mask[:, None]).to(length.dtype)
    q = length + protection
    u = ((length - rcut_smth) / (rcut - rcut_smth)).clamp(0.0, 1.0)
    sw = u**3 * (-6 * u**2 + 15 * u - 10) + 1.0
    em = torch.cat([sw / q, ev * (sw / q**2)], dim=-1)
    rr = (em - davg[center_type]) / dstd[center_type]
    moment_basis = rr
    if basis_dim > 4:
        lmax = {9: 2, 16: 3, 25: 4}[basis_dim]
        moment_basis = build_dpa1_moment_basis(
            rr,
            ev,
            sw,
            dstd[center_type, 0:1],
            edge_mask,
            lmax,
            protection,
        )
    if table.ndim == 4:
        # Reuse the graph reference, including constant tails and dG/ds.
        from deepmd.pt_expt.kernels.triton.dpa1.concat_table import lookup

        _, upper, _, step, coarse = info
        row = _cpu_pair_idx(edge_index, atype, type_one_side, ntypes)
        y = lookup(rr[:, 0], row, table, round(upper / step), step, coarse)
        return moment_basis, moment_basis[:, :, None] * y[:, None, :]

    ss = rr[:, 0:1]
    pair_idx = _cpu_pair_idx(edge_index, atype, type_one_side, ntypes)
    gate = gate_table[pair_idx]
    apumd = type_one_side == 2
    if apumd and smooth:
        center_type_for_stats = center_type.clamp_min(0)
        recovered = (
            rr[:, 0:1] * dstd[center_type_for_stats, 0:1]
            + davg[center_type_for_stats, 0:1]
        )
        switch_arg = 1.0 - rcut_smth * recovered
        sw = (-switch_arg * switch_arg * switch_arg + 1.0).clamp(0.0, 1.0)
        sw = sw * edge_mask[:, None].to(sw.dtype)
    # P3.3: an excluded pair's gate row is the -1 sentinel; its embedding --
    # value and derivatives -- is identically zero, as in the kernels.
    excluded = gate == EXCLUDED_GATE
    if smooth:
        gate = gate * sw
    n_edge = edge_vec.shape[0]
    em_x = ss.reshape(n_edge, 1)
    em_rr = moment_basis.reshape(n_edge, 1, basis_dim)
    two_embed = gate.reshape(n_edge, 1, ng)
    outer = _cpu_tabulate_se_atten(
        table, info, em_x, em_rr, two_embed, ng, excluded=excluded
    )
    return moment_basis, outer


def _cpu_outputs(
    moment_basis: torch.Tensor,
    outer: torch.Tensor,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    atype: torch.Tensor,
    type_embedding: torch.Tensor | None,
    degree_gain: torch.Tensor,
    ng: int,
    axis: int,
    concat_tebd: int,
    nnei: float,
    n_node: int,
    apumd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    outer = outer * edge_mask[:, None, None].to(outer.dtype)
    gr = torch.zeros(
        n_node,
        moment_basis.shape[-1],
        ng,
        dtype=outer.dtype,
        device=outer.device,
    )
    gr.index_add_(0, edge_index[1], outer)
    gr = gr / nnei
    gr_t = gr.permute(0, 2, 1)
    gr_axis = gr[:, :, :axis]
    if moment_basis.shape[-1] > 4:
        lmax = {9: 2, 16: 3, 25: 4}[moment_basis.shape[-1]]
        degree_weights = build_dpa1_degree_weights(degree_gain, lmax, gr)
        gr_axis = gr_axis * degree_weights.view(1, -1, 1)
    if apumd:
        grrg = apply_apumd_gr2d(gr_t, axis).reshape(n_node, ng * axis)
    else:
        grrg = torch.matmul(gr_t, gr_axis).reshape(n_node, ng * axis)
    rot_mat = gr_t[:, :, 1:4].contiguous()
    if concat_tebd:
        grrg = torch.cat([grrg, type_embedding[atype]], dim=-1)
    return grrg.contiguous(), rot_mat, gr


def _cpu_forward(
    edge_vec: torch.Tensor,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    destination_order: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    type_embedding: torch.Tensor,
    davg: torch.Tensor,
    inverse_stddev: torch.Tensor,
    degree_gain: torch.Tensor,
    table: torch.Tensor,
    gate_table: torch.Tensor,
    type_one_side: int,
    concat_tebd: int,
    write_rotation: int,
    smooth: int,
    axis: int,
    canonical: bool,
    lower: float,
    upper: float,
    table_max: float,
    stride0: float,
    stride1: float,
    rcut: float,
    rcut_smth: float,
    protection: float,
    nnei: float,
    basis_dim: int,
) -> tuple[torch.Tensor, ...]:
    n_node = atype.shape[0]
    table = decode_table_for_reference(table)
    ng = table.shape[-1] if table.ndim == 4 else table.shape[1] // 6
    # P3.6: the pair stride follows the gate table's row count (T or T^2),
    # the CUDA operators' single source; the type-embedding table may pad
    # rows above T (the canonical ABI passes ntypes + 1).
    ntypes = (
        gate_table.shape[0] if type_one_side == 1 else round(gate_table.shape[0] ** 0.5)
    )
    if n_node == 0:
        out_dim = ng * axis + (type_embedding.shape[1] if concat_tebd else 0)
        return (
            table.new_empty(0, out_dim),
            table.new_empty(0, ng, 3),
            table.new_empty(0, basis_dim, ng),
        )
    moment_basis, outer = _cpu_env_and_gg(
        edge_vec,
        edge_index,
        edge_mask,
        atype,
        gate_table,
        davg,
        torch.reciprocal(inverse_stddev),
        table,
        (lower, upper, table_max, stride0, stride1),
        type_one_side,
        smooth,
        ntypes,
        ng,
        rcut,
        rcut_smth,
        protection,
        basis_dim,
    )
    grrg, rot_mat, gr = _cpu_outputs(
        moment_basis,
        outer,
        edge_index,
        edge_mask,
        atype,
        type_embedding,
        degree_gain,
        ng,
        axis,
        concat_tebd,
        nnei,
        n_node,
        type_one_side == 2,
    )
    if not write_rotation:
        rot_mat = rot_mat.new_empty(0, ng, 3)
    return grrg, rot_mat, gr


def _cpu_backward(
    d_grrg: torch.Tensor,
    d_rot_mat: torch.Tensor | None,
    gr: torch.Tensor,
    edge_vec: torch.Tensor,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    destination_order: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    davg: torch.Tensor,
    inverse_stddev: torch.Tensor,
    degree_gain: torch.Tensor,
    table: torch.Tensor,
    gate_table: torch.Tensor,
    type_one_side: int,
    smooth: int,
    axis: int,
    canonical: bool,
    lower: float,
    upper: float,
    table_max: float,
    stride0: float,
    stride1: float,
    rcut: float,
    rcut_smth: float,
    protection: float,
    nnei: float,
) -> torch.Tensor:
    n_node = atype.shape[0]
    table = decode_table_for_reference(table)
    ng = table.shape[-1] if table.ndim == 4 else table.shape[1] // 6
    basis_dim = gr.shape[1]
    if n_node == 0:
        return torch.zeros_like(edge_vec)
    ntypes = (
        gate_table.shape[0] if type_one_side == 1 else round(gate_table.shape[0] ** 0.5)
    )
    ev = edge_vec.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        moment_basis, outer = _cpu_env_and_gg(
            ev,
            edge_index,
            edge_mask,
            atype,
            gate_table,
            davg,
            torch.reciprocal(inverse_stddev),
            table,
            (lower, upper, table_max, stride0, stride1),
            type_one_side,
            smooth,
            ntypes,
            ng,
            rcut,
            rcut_smth,
            protection,
            basis_dim,
        )
        grrg, rot_mat, _gr = _cpu_outputs(
            moment_basis,
            outer,
            edge_index,
            edge_mask,
            atype,
            None,
            degree_gain,
            ng,
            axis,
            0,
            nnei,
            n_node,
            type_one_side == 2,
        )
        loss = (grrg * d_grrg[:, : grrg.shape[1]].to(grrg.dtype)).sum()
        if d_rot_mat is not None:
            loss = loss + (rot_mat * d_rot_mat.to(rot_mat.dtype)).sum()
        (d_ev,) = torch.autograd.grad(loss, ev)
    return d_ev.to(edge_vec.dtype)


# ======================================================================
# Registration and the public wrapper
# ======================================================================
_cpu_library: torch.library.Library | None = None


def ensure_registered() -> None:
    """Register the fake / backward / CPU implementations for the ops.

    Idempotent; a no-op when the C++ operator library is not loaded.
    """
    global _cpu_library
    if _cpu_library is not None or not op_available():
        return
    torch.library.register_fake("deepmd::dpa1_graph_compress")(_forward_fake)
    torch.library.register_fake("deepmd::dpa1_graph_compress_backward")(_backward_fake)
    torch.library.register_autograd(
        "deepmd::dpa1_graph_compress", _backward, setup_context=_setup_context
    )
    _cpu_library = torch.library.Library("deepmd", "IMPL")
    _cpu_library.impl("dpa1_graph_compress", _cpu_forward, "CPU")
    _cpu_library.impl("dpa1_graph_compress_backward", _cpu_backward, "CPU")


def dpa1_graph_compress(
    desc: Any,
    graph: Any,
    atype: torch.Tensor,
    type_embedding: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the fused geo-compressed DPA1 strip descriptor from the edge stream.

    Numerically equivalent to the dense :meth:`DescrptDPA1._call_compressed`
    body on the attention-free strip configuration (up to fp32 summation order).
    ``edge_vec`` may arrive fp64; the operator computes in fp32 and the backward
    returns ``d_edge_vec`` in the leaf dtype.

    Parameters
    ----------
    desc : DescrptDPA1
        The pt_expt descriptor module with ``compress`` and ``geo_compress``
        enabled; must satisfy ``desc._fused_eligible("cuda")``.
    graph : NeighborGraph
        Lowered neighbor graph with ``edge_vec`` (E, 3), ``edge_index`` (2, E)
        and ``edge_mask`` (E,), plus a destination CSR view. The CSR may cover
        cached skin edges whose current cutoff mask is false.
    atype : torch.Tensor
        Flat node atom types with shape (N,), int64.
    type_embedding : torch.Tensor
        Type embedding table with shape (ntypes + 1, tebd_dim), fp32.

    Returns
    -------
    grrg : torch.Tensor
        Descriptor with shape (N, ng * axis [+ tebd_dim]), fp32.
    rot_mat : torch.Tensor
        Equivariant rotation matrix with shape (N, ng, 3), fp32.
    """
    ensure_registered()
    se = desc.se_atten
    ng = int(se.neuron[-1])
    axis = int(se.axis_neuron)
    # The kernel is instantiated at a fixed set of table widths; a descriptor
    # whose ``ng`` is not one of them runs at the next larger width with the
    # spline table and type-pair gate zero-padded, so the extra channels are
    # identically zero and are sliced off below. Excluded type pairs fold
    # into the gate first (P3.3).
    width = _bucket_width(ng)
    pad = width - ng
    # S1: the served table is the packed uint8 small table when the route is
    # on (see :mod:`.small_table`); the padding word follows the layout.
    compress_data, _segments = resolve_compress_table(desc)
    gate_table = excluded_gate_table(desc.type_embd_data.contiguous(), desc)
    if pad:
        word = 16 if compress_data.dtype == torch.uint8 else 6
        compress_data = torch.nn.functional.pad(compress_data, (0, pad * word))
        gate_table = torch.nn.functional.pad(gate_table, (0, pad))
    # The spline segment bounds / strides are baked as scalar constants (not a
    # host tensor) so the exported graph carries no CPU-resident operand. The
    # compress-info buffer is a graph constant; its values are read with proxy
    # tracing disabled so make_fx bakes plain floats rather than proxying the
    # scalar extraction.
    from torch.fx.experimental.proxy_tensor import (
        disable_proxy_modes_tracing,
    )

    with disable_proxy_modes_tracing():
        lower, upper, table_max, stride0, stride1 = compress_table_segments(desc)
    if graph.destination_order is None or graph.destination_row_ptr is None:
        raise ValueError("dpa1_graph_compress requires destination CSR topology")
    degree_gain = (
        se.adam_degree_gain_raw.to(torch.float32).contiguous()
        if se.adam_degree_gain_raw is not None
        else torch.empty(0, dtype=torch.float32, device=se.mean.device)
    )
    grrg, rot_mat, _moment = torch.ops.deepmd.dpa1_graph_compress(
        graph.edge_vec.contiguous(),
        graph.edge_index.contiguous(),
        graph.edge_mask.contiguous(),
        graph.destination_order.contiguous(),
        graph.destination_row_ptr.contiguous(),
        atype.contiguous(),
        type_embedding.contiguous(),
        se.mean[:, 0, :].contiguous(),
        torch.reciprocal(se.stddev[:, 0, :]).contiguous(),
        degree_gain,
        compress_data,
        gate_table,
        2 if getattr(se, "_apumd_enable", False) else int(se.type_one_side),
        int(desc.concat_output_tebd),
        1,
        int(se.smooth),
        int(se.axis_neuron),
        bool(graph.destination_sorted),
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
    if pad:
        # Drop the padding channels: the descriptor is stored channel-major
        # (i * axis + j, i in [0, width)), so the real block is the first
        # ng * axis columns; any concatenated type-embedding tail follows the
        # full width * axis span. The rotation matrix keeps its first ng rows.
        desc_block = grrg[:, : ng * axis]
        if desc.concat_output_tebd:
            grrg = torch.cat([desc_block, grrg[:, width * axis :]], dim=-1)
        else:
            grrg = desc_block
        rot_mat = rot_mat[:, :ng, :]
    return grrg, rot_mat


def dpa1_graph_compress_energy_force(
    desc: Any,
    fit: Any,
    graph: Any,
    atype: torch.Tensor,
    type_embedding: torch.Tensor,
    ownership: torch.Tensor,
    atom_bias: torch.Tensor,
    node_capacity: int,
    do_atomic_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate compressed DPA1 energy, force, and virial without autograd.

    The descriptor forward/backward and force assembly remain explicit custom
    operators in the exported graph. The fitting forward/backward is evaluated
    between them, so force is returned as a value and no autograd tape is
    retained. Destination/source CSR tensors are part of the graph contract and
    are reused by both descriptor and force kernels. A graph marked
    ``destination_sorted`` selects direct destination-major addressing; edge
    masks remain authoritative in both addressing modes. This inference-only
    path suppresses the unused rotation output, and fitting backward does not
    retain the descriptor after its last value use.

    Parameters
    ----------
    desc : DescrptDPA1
        The compressed pt_expt descriptor; must satisfy ``mega_eligible(desc)``
        and ``desc._fused_eligible("cuda")``.
    fit : EnergyFittingNet
        The pt_expt fitting module (see
        :func:`~deepmd.kernels.cuda.graph_fitting.fitting_eligible`).
    graph : NeighborGraph
        The lowered neighbor graph (``edge_vec``, ``edge_index``, ``edge_mask``,
        ``n_node``) with destination/source CSR. ``destination_sorted`` must be
        true only when ``destination_order`` is the identity permutation.
    atype : torch.Tensor
        Flat node atom types with shape (N,), int64.
    type_embedding : torch.Tensor
        Type embedding table with shape (ntypes + 1, tebd_dim), fp32.
    ownership : torch.Tensor
        Energy-contributing node mask with shape (N,), bool.
    atom_bias : torch.Tensor
        Combined fitting and atomic-model bias with shape (ntypes,).
    node_capacity : int
        Padded node-axis size ``N`` (the force / atom-virial scatter bound).
    do_atomic_virial : bool
        Whether to also assemble the per-atom virial.

    Returns
    -------
    energy : torch.Tensor
        Per-frame energy with shape (nf, 1), fp64.
    atom_energy : torch.Tensor
        Per-atom energy with shape (N, 1), fp64.
    force : torch.Tensor
        Per-atom force with shape (N, 3), fp32.
    virial : torch.Tensor
        Per-frame virial with shape (nf, 3, 3), fp32.
    atom_virial : torch.Tensor
        Per-atom virial with shape (N, 3, 3) when requested, else empty (0, 3, 3).
    """
    from deepmd.kernels.cuda.edge_force_virial import (
        edge_force_virial,
    )
    from deepmd.kernels.cuda.edge_force_virial import (
        ensure_registered as ensure_force_registered,
    )
    from deepmd.kernels.cuda.graph_fitting import (
        ensure_registered as ensure_fitting_registered,
    )

    ensure_registered()
    ensure_fitting_registered()
    ensure_force_registered()
    # P3.8: this chain's force / per-atom virial assembly
    # (canonical edge_force_virial over the dual CSR) reads the source CSR;
    # the placeholder pointers of DP_EXP_SKIP_SOURCE_CSR=1 would silently
    # zero their source half. The flag serves the fused canonical chain
    # only.
    import os

    if os.environ.get("DP_EXP_SKIP_SOURCE_CSR") == "1":
        raise ValueError(
            "DP_EXP_SKIP_SOURCE_CSR=1 emitted placeholder source-CSR "
            "pointers, which the dual-CSR energy-force chain reads; unset "
            "the flag for this path"
        )
    if (
        graph.destination_order is None
        or graph.destination_row_ptr is None
        or graph.source_order is None
        or graph.source_row_ptr is None
    ):
        raise ValueError(
            "compressed DPA1 inference requires destination/source CSR topology"
        )
    se = desc.se_atten
    # P3.2: a non-bucket channel count runs at the next instantiated width
    # with zero-padded tables; the first fitting weight is padded to match.
    compress_data, gate_table, width, ng = padded_compress_tables(desc)
    # S1: the operator computes in fp32 whatever table layout it serves, so
    # the edge stream casts to fp32, not to the table's storage dtype.
    edge_vec = graph.edge_vec.to(torch.float32).contiguous()
    # Scalar spline metadata baked as constants (see dpa1_graph_compress), read
    # with proxy tracing disabled so make_fx bakes plain floats.
    from torch.fx.experimental.proxy_tensor import (
        disable_proxy_modes_tracing,
    )

    with disable_proxy_modes_tracing():
        lower, upper, table_max, stride0, stride1 = compress_table_segments(desc)
    inverse_stddev = torch.reciprocal(se.stddev[:, 0, :]).contiguous()
    degree_gain = (
        se.adam_degree_gain_raw.to(torch.float32).contiguous()
        if se.adam_degree_gain_raw is not None
        else torch.empty(0, dtype=torch.float32, device=se.mean.device)
    )
    descriptor, _rotation, moment = torch.ops.deepmd.dpa1_graph_compress(
        edge_vec,
        graph.edge_index.contiguous(),
        graph.edge_mask.contiguous(),
        graph.destination_order.contiguous(),
        graph.destination_row_ptr.contiguous(),
        atype.contiguous(),
        type_embedding.contiguous(),
        se.mean[:, 0, :].contiguous(),
        inverse_stddev,
        degree_gain,
        compress_data,
        gate_table,
        2 if getattr(se, "_apumd_enable", False) else int(se.type_one_side),
        int(desc.concat_output_tebd),
        0,
        int(se.smooth),
        int(se.axis_neuron),
        bool(graph.destination_sorted),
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
        fitting_operator_arguments,
    )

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
    atom_bias = atom_bias.to(torch.float64).contiguous()
    atom_energy_raw, fitting_saved = torch.ops.deepmd.graph_fitting(
        descriptor,
        atype,
        network.weights,
        network.biases,
        network.residuals,
        network.head_weight,
        network.head_bias,
        atom_bias,
        network.activation,
    )
    owned = ownership[:, None].to(atom_energy_raw.dtype)
    energy_seed = owned
    atom_energy = atom_energy_raw * owned
    from deepmd.kernels.cuda.edge_force_virial import (
        frame_scalar_sum,
    )

    energy = frame_scalar_sum(atom_energy, graph.n_node)
    del descriptor
    descriptor_gradient = torch.ops.deepmd.graph_fitting_backward(
        energy_seed,
        fitting_saved,
        network.weights,
        network.biases,
        network.residuals,
        network.head_weight,
        network.activation,
    )
    del fitting_saved
    edge_gradient = torch.ops.deepmd.dpa1_graph_compress_backward(
        descriptor_gradient,
        None,
        moment,
        edge_vec,
        graph.edge_index,
        graph.edge_mask,
        graph.destination_order,
        graph.destination_row_ptr,
        atype,
        se.mean[:, 0, :].contiguous(),
        inverse_stddev,
        degree_gain,
        compress_data,
        gate_table,
        2 if getattr(se, "_apumd_enable", False) else int(se.type_one_side),
        int(se.smooth),
        int(se.axis_neuron),
        bool(graph.destination_sorted),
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
    force, atom_virial, virial, _ = edge_force_virial(
        edge_gradient,
        edge_vec,
        graph.edge_index,
        graph.edge_mask,
        graph.destination_order,
        graph.destination_row_ptr,
        graph.source_order,
        graph.source_row_ptr,
        graph.n_node,
        edge_vec.new_empty(0),
        node_capacity,
        do_atomic_virial,
    )
    return energy, atom_energy, force, virial, atom_virial
