# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1-L0 concat splines by neighbor or ordered (center, neighbor) pair."""

import copy
import math
from typing import Any

import torch

from deepmd.pt_expt.kernels.triton.dpa1.activation import TRITON_AVAILABLE
from deepmd.pt_expt.kernels.triton.env_mat import edge_env_mat
from deepmd.pt_expt.kernels.utils import triton_infer_level


def _coefficients(
    net: Any, embedding: torch.Tensor, knots: torch.Tensor
) -> torch.Tensor:
    """Match value and two derivatives at both ends in unit-cell coordinates."""

    def evaluate(s: torch.Tensor) -> torch.Tensor:
        return net.call(torch.cat((s, embedding.expand(s.shape[0], -1)), dim=1))

    def value_and_slope(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Each row is independent, so a single JVP gives all channel slopes.
        return torch.autograd.functional.jvp(
            evaluate, s, torch.ones_like(s), create_graph=True
        )

    # Reverse-over-reverse JVP also supports SiLU, whose backward does not
    # implement nested forward AD on all supported PyTorch releases.
    (y, dy), (_, ddy) = torch.autograd.functional.jvp(
        value_and_slope, knots, torch.ones_like(knots)
    )
    width = knots[1:] - knots[:-1]
    c0, c1, c2 = y[:-1], width * dy[:-1], 0.5 * width.square() * ddy[:-1]
    a = y[1:] - c0 - c1 - c2
    b = width * dy[1:] - c1 - 2 * c2
    c = width.square() * ddy[1:] - 2 * c2
    return torch.stack(
        (
            c0,
            c1,
            c2,
            10 * a - 4 * b + c / 2,
            -15 * a + 7 * b - c,
            6 * a - 3 * b + c / 2,
        ),
        dim=1,
    )


@torch.inference_mode(False)
@torch.no_grad()
def build_tables(
    desc: Any,
    min_nbor_dist: float,
    table_extrapolate: float,
    table_stride_1: float,
    table_stride_2: float,
    check_frequency: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tabulate the original concat network without changing any parameters."""
    se = desc.se_atten
    if check_frequency != -1:
        raise ValueError("Concat tables do not support runtime overflow checks.")
    if (
        not all(
            math.isfinite(x) and x > 0
            for x in (min_nbor_dist, table_stride_1, table_stride_2, table_extrapolate)
        )
        or table_extrapolate < 1
    ):
        raise ValueError(
            "Expected positive distances and strides and extrapolate >= 1."
        )
    if any(
        str(layer.activation_function).lower() not in {"tanh", "silu"}
        for layer in se.embeddings[0].layers
    ):
        raise ValueError("Concat tables require tanh or silu embedding activations.")
    if torch.any(se.mean != 0) or not torch.all(
        torch.isfinite(se.stddev) & (se.stddev > 0)
    ):
        raise ValueError(
            "Concat tables require zero means and finite positive standard deviations."
        )
    # The smooth switch is at most one. Cover every center's normalization
    # with the same grid. Two-sided networks also need the center type.
    upper = 1.0 / (float(min_nbor_dist) * float(se.stddev[:, :, 0].min()))
    fine = math.ceil(upper / table_stride_1)
    split = fine * table_stride_1
    coarse = math.ceil((table_extrapolate - 1) * split / table_stride_2)
    kwargs = {"dtype": torch.float64, "device": se.mean.device}
    grid = torch.cat(
        (
            torch.arange(fine + 1, **kwargs) * table_stride_1,
            split + torch.arange(1, coarse + 1, **kwargs) * table_stride_2,
        )
    )[:, None]
    # Subtractions in the quintic coefficients lose accuracy in float32.
    # Evaluate the small, frozen network in fp64, then cast once per table.
    net = copy.deepcopy(se.embeddings[0]).double()
    embeddings = desc.type_embedding.call()[: se.ntypes].double()
    # Keep the one-sided archive layout. With two embeddings, row c*T+n
    # evaluates [radial, neighbor, center], in the original MLP input order.
    # Write in place to avoid retaining a second T**2 set of tables.
    rows = se.ntypes if se.type_one_side else se.ntypes**2
    shape = (rows, fine + coarse, 6, se.neuron[-1])
    if se.mean.is_cuda:
        free, _ = torch.cuda.mem_get_info(se.mean.device)
        cached = torch.cuda.memory_reserved(
            se.mean.device
        ) - torch.cuda.memory_allocated(se.mean.device)
        required = math.prod(shape) * se.mean.element_size()
        if required > free + cached:
            raise MemoryError(
                f"Concat coefficients alone require {required / 2**30:.2f} GiB "
                f"for {rows} tables. Use a larger device or a coarser grid."
            )
    table = se.mean.new_empty(shape)
    finite = torch.ones((), dtype=torch.bool, device=se.mean.device)
    for row in range(rows):
        center, neighbor = divmod(row, se.ntypes)
        e = embeddings[neighbor]
        if not se.type_one_side:
            e = torch.cat((e, embeddings[center]))
        table[row].copy_(_coefficients(net, e, grid))
        finite.logical_and_(torch.isfinite(table[row]).all())
    if not finite:
        raise ValueError("Nonfinite coefficient in concat embedding table.")
    info = torch.tensor(
        [fine, table_stride_1, table_stride_2], dtype=torch.float64, device="cpu"
    )
    return table, info


def _table_rows(
    neighbor: torch.Tensor, center: torch.Tensor, ntypes: int
) -> torch.Tensor:
    """Mask padding before flattening so type -1 cannot alias another row."""
    valid = (neighbor >= 0) & (neighbor < ntypes) & (center >= 0) & (center < ntypes)
    return torch.where(valid, center * ntypes + neighbor, -1)


def call_dense(
    desc: Any, coord_ext: torch.Tensor, atype_ext: torch.Tensor, nlist: torch.Tensor
) -> Any:
    """Evaluate the same per-type polynomials on the padded neighbor list."""
    from deepmd.pt_expt.descriptor.dpa1 import _env_mat, _grrg_from_moment
    from deepmd.pt_expt.kernels.triton.dpa1.concat_table import lookup

    nf, nloc, nnei, ng, nfnl, rr, _, ss, sw, indices, tebd = _env_mat(
        desc, coord_ext, atype_ext, nlist
    )
    neighbor = torch.gather(atype_ext, 1, indices.reshape(nf, -1)).reshape(-1)
    if not desc.se_atten.type_one_side:
        center = atype_ext[:, :nloc, None].expand(-1, -1, nnei).reshape(-1)
        neighbor = _table_rows(neighbor, center, desc.se_atten.ntypes)
    gg = lookup(ss.reshape(-1), neighbor, desc.compress_data[0], *desc.concat_grid)
    moment = torch.matmul(rr.transpose(1, 2), gg.reshape(nfnl, nnei, ng))
    return _grrg_from_moment(
        desc, moment, tebd, coord_ext, atype_ext, nf, nloc, nnei, ng, sw
    )


def call_graph(
    desc: Any, graph: Any, atype: torch.Tensor, type_embedding: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce table values into DPA1 moments on the existing graph ABI."""
    from deepmd.pt_expt.kernels.triton.dpa1.concat_table import concat_moment, lookup

    se = desc.se_atten
    src, dst = graph.edge_index[0], graph.edge_index[1]
    neighbor = atype[src]
    center = atype[dst]
    if not se.type_one_side:
        neighbor = _table_rows(neighbor, center, se.ntypes)
    rr = edge_env_mat(
        graph.edge_vec,
        center.clamp_min(0),
        se.mean[:, 0, :],
        se.stddev[:, 0, :],
        se.rcut,
        se.rcut_smth,
        protection=se.env_protection,
        edge_mask=graph.edge_mask,
    )
    n = atype.shape[0]
    table = desc.compress_data[0]
    order = getattr(graph, "destination_order", None)
    row_ptr = getattr(graph, "destination_row_ptr", None)
    if (
        TRITON_AVAILABLE
        and triton_infer_level() >= 1
        and order is not None
        and row_ptr is not None
    ):
        moment = concat_moment(
            rr.contiguous(),
            neighbor,
            dst,
            graph.edge_mask,
            order,
            row_ptr,
            table,
            n,
            *desc.concat_grid,
        )
    else:
        gg = lookup(rr[:, 0], neighbor, table, *desc.concat_grid)
        outer = rr[:, :, None] * gg[:, None, :] * graph.edge_mask[:, None, None]
        moment = rr.new_zeros((n, 4, se.neuron[-1])).index_add(0, dst, outer)
    gr = moment / se.nnei
    transposed = gr.transpose(1, 2)
    result = (transposed @ gr[:, :, : se.axis_neuron]).reshape(
        n, se.neuron[-1] * se.axis_neuron
    )
    if desc.concat_output_tebd:
        result = torch.cat((result, type_embedding[atype]), dim=-1)
    return result, transposed[:, :, 1:4]
