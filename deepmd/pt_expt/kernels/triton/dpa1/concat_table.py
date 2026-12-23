# SPDX-License-Identifier: LGPL-3.0-or-later
# pyright: reportMissingImports=false
# ruff: noqa: ANN001, ANN202
"""DPA1-L0 concat tables fused with the graph moment reduction.

The expansion coefficients are in powers of the normalized interval coordinate,
with one table per neighbor type or ordered (center, neighbor) pair. The
caller supplies the flattened row index. Only the normalized environment
matrix carries a force gradient.
"""

from __future__ import (
    annotations,
)

import torch
from torch import (
    Tensor,
)
from torch.library import (
    triton_op,
    wrap_triton,
)

from deepmd.pt_expt.kernels.triton.dpa1.activation import (
    TRITON_AVAILABLE,
)


def _lookup_reference(s, neighbor, table, n_fine, step, coarse_step):
    """Evaluate a quintic and its derivative, constant outside the grid."""
    valid = (neighbor >= 0) & (neighbor < table.shape[0])
    t = torch.where(valid, neighbor, 0).long()
    s = torch.where(valid, s, 0.0)
    boundary = n_fine * step
    end = boundary + (table.shape[1] - n_fine) * coarse_step
    differentiable = valid & (s >= 0) & (s <= end)
    s = s.clamp(0.0, end)
    coarse = (s >= boundary) & (n_fine < table.shape[1])
    width = torch.where(coarse, s.new_full((), coarse_step), s.new_full((), step))
    offset = torch.where(coarse, n_fine, 0)
    base = torch.where(coarse, s.new_full((), boundary), 0.0)
    i = (offset + ((s - base) / width).floor().long()).clamp(0, table.shape[1] - 1)
    origin = base + (i - offset).to(s.dtype) * width
    raw = (s - origin) / width
    # Roundoff at a shared knot can put raw just outside [0, 1]. Clamp its
    # value, but only the physical domain boundaries should clip the gradient.
    u = (raw + (raw.clamp(0.0, 1.0) - raw).detach())[:, None]
    coeff = table[t, i]
    y = coeff[:, 5]
    dy = torch.zeros_like(y)
    for k in range(4, -1, -1):
        dy = dy * u + y
        y = y * u + coeff[:, k]
    dy = torch.where(differentiable[:, None], dy / width[:, None], 0.0)
    return torch.where(valid[:, None], y, 0.0), dy


def lookup(
    s: Tensor,
    neighbor: Tensor,
    table: Tensor,
    n_fine: int,
    step: float,
    coarse_step: float,
) -> Tensor:
    """Evaluate a neighbor-specific table at each normalized radial input.

    Inputs s and neighbor have shape (E,). Invalid neighbor types give zeros.
    """
    return _lookup_reference(s, neighbor, table, n_fine, step, coarse_step)[0]


if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _lookup(
        table,
        s,
        t,
        valid,
        c,
        NT: tl.constexpr,
        NB: tl.constexpr,
        NG: tl.constexpr,
        NF: tl.constexpr,
        STEP: tl.constexpr,
        COARSE: tl.constexpr,
    ):
        # Preserve double precision step sizes even though a runtime scalar
        # float argument to a Triton kernel would have fp32 precision.
        h = tl.full((), STEP, s.dtype)
        hc = tl.full((), COARSE, s.dtype)
        # Round the grid endpoints once, like torch.clamp in the reference.
        # Multiplying an already rounded fp32 step can lose a boundary edge.
        boundary = tl.full((), NF * STEP, s.dtype)
        end = tl.full((), NF * STEP + (NB - NF) * COARSE, s.dtype)
        differentiable = (s >= 0.0) & (s <= end)
        s = tl.maximum(0.0, tl.minimum(s, end))
        coarse = (s >= boundary) & (NF < NB)
        width = tl.where(coarse, hc, h)
        offset = tl.where(coarse, NF, 0)
        base = tl.where(coarse, boundary, 0.0)
        # The fine and coarse grids both start with a nonnegative local index.
        index = tl.maximum(0.0, tl.minimum((s - base) / width, NB - 1.0))
        i = tl.minimum(offset + index.to(tl.int32), NB - 1)
        origin = base + (i - offset).to(s.dtype) * width
        raw = (s - origin) / width
        u = tl.maximum(0.0, tl.minimum(raw, 1.0))[:, None]
        ok = valid & (t >= 0) & (t < NT)
        m = ok[:, None] & (c[None, :] < NG)
        row = (t.to(tl.int64) * NB + i) * (6 * NG)
        ptr = table + row[:, None] + c[None, :]
        y = tl.load(ptr + 5 * NG, mask=m, other=0.0)
        dy = y * 0.0
        for j in tl.static_range(5):
            dy = dy * u + y
            y = y * u + tl.load(ptr + (4 - j) * NG, mask=m, other=0.0)
        inv = tl.where(differentiable, 1.0 / width, 0.0)
        return y, dy * inv[:, None]

    @triton.jit
    def _concat_moment_fwd_kernel(
        rr,
        neighbor,
        mask,
        order,
        row_ptr,
        table,
        out,
        NT: tl.constexpr,
        NB: tl.constexpr,
        NG: tl.constexpr,
        NF: tl.constexpr,
        STEP: tl.constexpr,
        COARSE: tl.constexpr,
        BE: tl.constexpr,
        BG: tl.constexpr,
    ):
        """One destination row per program, streaming real edges in CSR order."""
        node = tl.program_id(0)
        c = tl.arange(0, BG)
        start = tl.load(row_ptr + node)
        end = tl.load(row_ptr + node + 1)
        dtype = rr.dtype.element_ty
        g0 = tl.zeros((BG,), dtype=dtype)
        g1 = tl.zeros((BG,), dtype=dtype)
        g2 = tl.zeros((BG,), dtype=dtype)
        g3 = tl.zeros((BG,), dtype=dtype)
        for first in range(start, end, BE):
            pos = first + tl.arange(0, BE)
            edge = tl.load(order + pos, mask=pos < end, other=0).to(tl.int64)
            valid = tl.load(mask + edge, mask=pos < end, other=0) != 0
            t = tl.load(neighbor + edge, mask=valid, other=0)
            s = tl.load(rr + 4 * edge, mask=valid, other=0.0)
            y, _ = _lookup(table, s, t, valid, c, NT, NB, NG, NF, STEP, COARSE)
            g0 += tl.sum(y * s[:, None], axis=0)
            g1 += tl.sum(
                y * tl.load(rr + 4 * edge + 1, mask=valid, other=0.0)[:, None], axis=0
            )
            g2 += tl.sum(
                y * tl.load(rr + 4 * edge + 2, mask=valid, other=0.0)[:, None], axis=0
            )
            g3 += tl.sum(
                y * tl.load(rr + 4 * edge + 3, mask=valid, other=0.0)[:, None], axis=0
            )
        ptr = out + node * (4 * NG) + c
        tl.store(ptr, g0, mask=c < NG)
        tl.store(ptr + NG, g1, mask=c < NG)
        tl.store(ptr + 2 * NG, g2, mask=c < NG)
        tl.store(ptr + 3 * NG, g3, mask=c < NG)

    @triton.jit
    def _concat_moment_bwd_kernel(
        grad,
        rr,
        neighbor,
        dst,
        mask,
        table,
        dr,
        n_edge,
        NT: tl.constexpr,
        NB: tl.constexpr,
        NG: tl.constexpr,
        NF: tl.constexpr,
        STEP: tl.constexpr,
        COARSE: tl.constexpr,
        BE: tl.constexpr,
        BG: tl.constexpr,
    ):
        """Gather upstream moments by destination and recompute G and G'."""
        edge = (tl.program_id(0) * BE + tl.arange(0, BE)).to(tl.int64)
        c = tl.arange(0, BG)
        valid = tl.load(mask + edge, mask=edge < n_edge, other=0) != 0
        t = tl.load(neighbor + edge, mask=valid, other=0)
        s = tl.load(rr + 4 * edge, mask=valid, other=0.0)
        y, dy = _lookup(table, s, t, valid, c, NT, NB, NG, NF, STEP, COARSE)
        node = tl.load(dst + edge, mask=valid, other=0).to(tl.int64)
        ptr = grad + node[:, None] * (4 * NG) + c[None, :]
        m = valid[:, None] & (c[None, :] < NG)
        grad0 = tl.load(ptr, mask=m, other=0.0)
        dg = grad0 * s[:, None]
        for j in tl.static_range(1, 4):
            gj = tl.load(ptr + j * NG, mask=m, other=0.0)
            dg += gj * tl.load(rr + edge * 4 + j, mask=valid, other=0.0)[:, None]
            tl.store(dr + edge * 4 + j, tl.sum(y * gj, axis=1), mask=edge < n_edge)
        ds = tl.sum(y * grad0 + dy * dg, axis=1)
        tl.store(dr + edge * 4, ds, mask=edge < n_edge)


def _forward(
    rr: Tensor,
    neighbor: Tensor,
    dst: Tensor,
    mask: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    table: Tensor,
    n_atoms: int,
    n_fine: int,
    step: float,
    coarse_step: float,
) -> Tensor:
    nt, nb, _, ng = table.shape
    if not (TRITON_AVAILABLE and rr.is_cuda):
        rr = torch.where(mask[:, None], rr, 0.0)
        dst = torch.where(mask, dst, 0).long()
        y = lookup(rr[:, 0], neighbor, table, n_fine, step, coarse_step)
        out = rr.new_zeros((n_atoms, 4, ng))
        return out.index_add(0, dst, rr[:, :, None] * y[:, None, :])
    out = rr.new_empty((n_atoms, 4, ng))
    wrap_triton(_concat_moment_fwd_kernel)[(n_atoms,)](
        rr,
        neighbor,
        mask,
        order,
        row_ptr,
        table,
        out,
        NT=nt,
        NB=nb,
        NG=ng,
        NF=n_fine,
        STEP=step,
        COARSE=coarse_step,
        BE=16,
        BG=triton.next_power_of_2(ng),
        num_warps=4,
    )
    return out


def _backward(
    grad: Tensor,
    rr: Tensor,
    neighbor: Tensor,
    dst: Tensor,
    mask: Tensor,
    table: Tensor,
    n_fine: int,
    step: float,
    coarse_step: float,
) -> Tensor:
    if not (TRITON_AVAILABLE and rr.is_cuda):
        rr = torch.where(mask[:, None], rr, 0.0)
        dst = torch.where(mask, dst, 0).long()
        y, dy = _lookup_reference(rr[:, 0], neighbor, table, n_fine, step, coarse_step)
        g = grad.index_select(0, dst)
        dr = (g * y[:, None, :]).sum(-1)
        ds = ((g * rr[:, :, None]).sum(1) * dy).sum(-1)
        dr = torch.cat([(dr[:, 0] + ds)[:, None], dr[:, 1:]], dim=1)
        return torch.where(mask[:, None], dr, 0.0)
    nt, nb, _, ng = table.shape
    dr = torch.empty_like(rr)
    grid = (triton.cdiv(rr.shape[0], 16),)
    wrap_triton(_concat_moment_bwd_kernel)[grid](
        grad.contiguous(),
        rr,
        neighbor,
        dst,
        mask,
        table,
        dr,
        rr.shape[0],
        NT=nt,
        NB=nb,
        NG=ng,
        NF=n_fine,
        STEP=step,
        COARSE=coarse_step,
        BE=16,
        BG=triton.next_power_of_2(ng),
        num_warps=4,
    )
    return dr


_moment_op = triton_op("dpa1_triton::concat_moment", mutates_args=())(_forward)
_grad_op = triton_op("dpa1_triton::concat_moment_grad", mutates_args=())(_backward)


@_moment_op.register_fake
def _(
    rr, neighbor, dst, mask, order, row_ptr, table, n_atoms, n_fine, step, coarse_step
):
    return rr.new_empty((n_atoms, 4, table.shape[-1]))


@_grad_op.register_fake
def _(grad, rr, neighbor, dst, mask, table, n_fine, step, coarse_step):
    return torch.empty_like(rr)


def _setup_context(ctx, inputs, output):
    rr, neighbor, dst, mask, _, _, table, _, n_fine, step, coarse_step = inputs
    ctx.save_for_backward(rr, neighbor, dst, mask, table)
    ctx.grid = (n_fine, step, coarse_step)


def _moment_backward(ctx, grad):
    dr = _grad_op(grad.contiguous(), *ctx.saved_tensors, *ctx.grid)
    return (dr,) + (None,) * 10


_moment_op.register_autograd(_moment_backward, setup_context=_setup_context)


def concat_moment(
    rr: Tensor,
    neighbor: Tensor,
    dst: Tensor,
    mask: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    table: Tensor,
    n_atoms: int,
    n_fine: int,
    step: float,
    coarse_step: float,
) -> Tensor:
    """Sum the unnormalized (N, 4, ng) moments for a destination CSR graph.

    rr has shape (E, 4). table has shape (ntypes, intervals, 6, ng) with
    increasing powers along its third axis. The first n_fine intervals have
    width step and the remaining ones have width coarse_step. Keep the op in
    CPU traces so that AOTInductor can lower the CUDA program at export.
    """
    return _moment_op(
        rr.contiguous(),
        neighbor.contiguous(),
        dst.contiguous(),
        mask.contiguous(),
        order.contiguous(),
        row_ptr.contiguous(),
        table.contiguous(),
        n_atoms,
        n_fine,
        step,
        coarse_step,
    )
