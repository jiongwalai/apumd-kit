# SPDX-License-Identifier: LGPL-3.0-or-later
"""S1 small radial table: coarsened rebuild, mixed-precision packing, routing.

The production radial table of the compressed DPA1 descriptor stores five
quintic Hermite coefficients per channel per row in fp32 -- for the reference
model ``(5740, 192)``, 768 B per row. Two structural facts let the scans read
a much smaller table at equal-or-better accuracy (python criteria,
``_scratch/p4_table_check``):

* **Coarsening.** The tabulated network is smooth on the scale of the
  production strides: rebuilding the quintic on a 16x coarser two-segment
  grid (``ceil(n0 / 16) + ceil(n1 / 16)`` = 360 rows for the reference
  model) costs ~1.1e-9 against the true network -- free under the 7.8e-6
  production table error, with the h^6 convergence margin to spare.
* **Mixed precision.** The value and slope coefficients ``c0``/``c1``
  dominate the evaluation error and must stay fp32; the curvature-and-up
  coefficients ``c2..c5`` enter scaled by ``h^2..h^5`` and store fine in
  fp16. A row shrinks from ``24 W`` to ``16 W`` bytes (768 -> 512 B at
  ``W = 32``) and the error stays at the E0 level; the combined table is
  ~180 KB and stays L2-resident on V100.

The rebuild needs only the production fp32 table itself: knot values,
slopes, and curvatures are recovered analytically from the stored quintic
pieces, so an existing artifact converts without re-running the embedding
network (a k=1 rebuild reproduces the production rows to ~1e-15, which the
criteria verified against the true network semantics).

Packed layout (one 16-byte word per (row, channel), little endian)::

    +0 c0 fp32 | +4 c1 fp32 | +8 c2 fp16 | +10 c3 fp16 | +12 c4 fp16 | +14 c5 fp16

The kernel reads one aligned 16-byte word per channel; the uint8 dtype of
the packed tensor is the format flag the CUDA operators dispatch on.

Routing is opt-in twice over: the descriptor must carry small-table data
(``se_atten.compress_small_data`` / ``compress_small_info``, built at freeze
time under ``DP_TABLE_SMALL=1`` or attached by an artifact transform) *and*
``DP_TABLE_SMALL`` must be set when the graph is traced, so a deployment
decides per export and an untouched artifact keeps the production fp32 path
bit for bit.
"""

from __future__ import annotations

import os
from typing import Any

import torch

_TABLE_SMALL_ENV = "DP_TABLE_SMALL"

#: Length of the production ``compress_info`` prefix the scans consume.
_INFO_FIELDS = 5

#: The format flag stored at index 6 of the extended ``compress_small_info``.
SMALL_TABLE_FORMAT = 1


def small_table_enabled() -> bool:
    """Whether the S1 small-table route is requested (``DP_TABLE_SMALL``)."""
    raw = os.environ.get(_TABLE_SMALL_ENV, "").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def _evaluate_segments(
    table: torch.Tensor,
    xx: torch.Tensor,
    lower: float,
    upper: float,
    table_max: float,
    stride0: float,
    stride1: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Value, slope, and curvature of the production table at ``xx``.

    ``table`` is the fp32 ``(S, 6 * W)`` coefficient rows; the pieces are
    evaluated in fp64 so the resampled knots carry no avoidable rounding.
    """
    tbl = table.detach().to(torch.float64).reshape(table.shape[0], -1, 6)
    segments = tbl.shape[0]
    n0 = round((upper - lower) / stride0)
    x = xx.to(torch.float64)
    below = x < upper
    idx_f = torch.floor((x - lower) / stride0).long().clamp_(0, max(n0 - 1, 0))
    idx_c = (n0 + torch.floor((x - upper) / stride1).long()).clamp_(n0, segments - 1)
    idx = torch.where(below, idx_f, idx_c)
    base = torch.where(
        below,
        lower + idx_f.to(torch.float64) * stride0,
        upper + (idx_c.to(torch.float64) - n0) * stride1,
    )
    d = (x - base).unsqueeze(-1)
    c = tbl[idx]
    c0, c1, c2, c3, c4, c5 = (c[..., i] for i in range(6))
    d2 = d * d
    d3 = d2 * d
    d4 = d2 * d2
    d5 = d4 * d
    value = c0 + c1 * d + c2 * d2 + c3 * d3 + c4 * d4 + c5 * d5
    slope = c1 + 2 * c2 * d + 3 * c3 * d2 + 4 * c4 * d3 + 5 * c5 * d4
    curvature = 2 * c2 + 6 * c3 * d + 12 * c4 * d2 + 20 * c5 * d3
    return value, slope, curvature


def rebuild_small_table(
    table: torch.Tensor,
    info: list[float] | tuple[float, ...],
    coarsen: int = 16,
) -> tuple[torch.Tensor, list[float]]:
    """Rebuild the quintic table on a ``coarsen``-times coarser grid.

    Parameters
    ----------
    table
        Production coefficient rows ``(S, 6 * W)`` (fp32 or fp64).
    info
        ``compress_info`` scalars ``[lower, upper, table_max, stride0,
        stride1, ...]``.
    coarsen
        Factor applied to both segments (the criteria's optimum, 16/16).

    Returns
    -------
    coeff
        ``(S', 6 * W)`` fp64 coefficient rows of the coarsened grid.
    small_info
        The extended ``compress_info`` of the small table:
        ``[lower, upper, table_max, stride0', stride1', check, format,
        stride0, stride1]`` -- the first five entries describe the coarser
        grid; the trailing triple keeps the legacy strides and the format
        flag (``1``) as the artifact metadata.
    """
    lower, upper, table_max, stride0, stride1 = (float(v) for v in info[:_INFO_FIELDS])
    check = int(info[5]) if len(info) > _INFO_FIELDS else -1
    segments = int(table.shape[0])
    n0 = round((upper - lower) / stride0)
    n1 = segments - n0
    if not 0 < n0 <= segments or n1 < 0:
        raise ValueError(
            f"rebuild_small_table: inconsistent table geometry S={segments} "
            f"n0={n0} n1={n1} from info={list(info[:_INFO_FIELDS])}"
        )
    m0 = max(1, -(-n0 // coarsen))
    m1 = max(1, -(-n1 // coarsen))
    # anchor to the input table: the tests package pins an intentionally
    # invalid default CUDA device, so no tensor may rely on the default
    fine = (
        lower
        + (upper - lower)
        * torch.arange(m0 + 1, dtype=torch.float64, device=table.device)
        / m0
    )
    coarse = (
        upper
        + (table_max - upper)
        * torch.arange(m1 + 1, dtype=torch.float64, device=table.device)
        / m1
    )
    knots = torch.cat([fine, coarse[1:]])
    value, slope, curvature = _evaluate_segments(
        table, knots, lower, upper, table_max, stride0, stride1
    )

    def segment_rows(
        v: torch.Tensor,
        s: torch.Tensor,
        a: torch.Tensor,
        h: float,
    ) -> torch.Tensor:
        v0, s0, a0 = v[:-1], s[:-1], a[:-1]
        v1, s1, a1 = v[1:], s[1:], a[1:]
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
            device=v.device,
        )
        c345 = torch.einsum("ij,jkw->ikw", torch.linalg.inv(matrix), rhs)
        return torch.stack([v0, s0, 0.5 * a0, c345[0], c345[1], c345[2]], dim=-1)

    rows = torch.cat(
        [
            segment_rows(
                value[: m0 + 1],
                slope[: m0 + 1],
                curvature[: m0 + 1],
                (upper - lower) / m0,
            ),
            segment_rows(
                value[m0:],
                slope[m0:],
                curvature[m0:],
                (table_max - upper) / m1,
            ),
        ],
        dim=0,
    )
    small_info = [
        lower,
        upper,
        table_max,
        (upper - lower) / m0,
        (table_max - upper) / m1,
        float(check),
        float(SMALL_TABLE_FORMAT),
        stride0,
        stride1,
    ]
    return rows.reshape(rows.shape[0], -1), small_info


def pack_small_table(coeff: torch.Tensor) -> torch.Tensor:
    """Pack fp64/fp32 coefficient rows into the uint8 mixed-precision layout.

    ``coeff`` is ``(S', W, 6)`` or ``(S', 6 * W)``; the result is
    ``(S', 16 * W)`` uint8 with one 16-byte word per channel: ``c0``/``c1``
    fp32 then ``c2..c5`` fp16, little endian (the kernel reads the word as
    one aligned ``uint4``).
    """
    flat = coeff.detach().reshape(coeff.shape[0], -1)
    if flat.shape[1] % 6:
        raise ValueError(
            f"pack_small_table: coefficient row must be 6 * W, got {flat.shape[1]}"
        )
    width = flat.shape[1] // 6
    rows = flat.reshape(-1, width, 6)
    words = torch.zeros(
        rows.shape[0], width, 4, dtype=torch.float32, device=rows.device
    )
    words[..., :2] = rows[..., :2].to(torch.float32)
    raw = words.view(torch.uint8).reshape(-1, width, 16)
    raw[..., 8:] = rows[..., 2:].to(torch.float16).view(torch.uint8)
    return raw.reshape(-1, width * 16).contiguous()


def unpack_small_table(packed: torch.Tensor) -> torch.Tensor:
    """Decode the packed rows to fp32 coefficients ``(S', 6 * W)``.

    The fp16 members keep the rounding the packed layout stores -- this is
    the exact coefficient set the CUDA kernel evaluates, so the CPU
    reference path and the parity tests read the same numbers.
    """
    if packed.dim() != 2 or packed.shape[1] % 16:
        raise ValueError(
            "unpack_small_table: packed table must be (S, 16 * W), got "
            f"{tuple(packed.shape)}"
        )
    rows_count, row_bytes = packed.shape
    width = row_bytes // 16
    raw = packed.reshape(rows_count, width, 16)
    c01 = raw[..., :8].contiguous().view(torch.float32)
    c25 = raw[..., 8:].contiguous().view(torch.float16).to(torch.float32)
    coeff = torch.cat([c01, c25], dim=-1)
    return coeff.reshape(rows_count, 6 * width).contiguous()


def decode_table_for_reference(table: torch.Tensor) -> torch.Tensor:
    """Decode a packed small table for the fp32 CPU reference path.

    A legacy fp32 table passes through unchanged; a packed uint8 table
    decodes to its ``(S', 6 * W)`` fp32 coefficients, which the reference
    evaluator consumes with the small strides the caller already holds.
    """
    if table.dtype != torch.uint8:
        return table
    return unpack_small_table(table)


def _small_route(desc: Any) -> torch.Tensor | None:
    """The packed small table when the descriptor and the route serve it."""
    se = desc.se_atten
    small = getattr(se, "compress_small_data", None)
    if (
        small is None
        or not len(small)
        or not small[0].numel()
        or not small_table_enabled()
    ):
        return None
    packed = small[0].contiguous()
    target = getattr(desc, "compress_data", None)
    if target is not None and len(target) and packed.device != target[0].device:
        packed = packed.to(target[0].device)
    return packed


def _production_table(desc: Any) -> torch.Tensor:
    """The production fp32 rows, from the wrapper or the block itself."""
    data = getattr(desc, "compress_data", None)
    if data is None:
        data = desc.se_atten.compress_data
    return data[0].contiguous()


def resolve_radial_table(desc: Any) -> torch.Tensor:
    """The radial table the operators should read (rows only).

    The packed uint8 small table under the route, the production fp32 rows
    otherwise. Segment-free: padding helpers and tests that only need the
    rows call this and stay agnostic of the info buffer's home.
    """
    packed = _small_route(desc)
    return packed if packed is not None else _production_table(desc)


def resolve_compress_table(desc: Any) -> tuple[torch.Tensor, tuple[float, ...]]:
    """The radial table and segment scalars the operators should read.

    Returns ``(table, (lower, upper, table_max, stride0, stride1))``. The
    S1 route serves when the descriptor carries small-table data and
    ``DP_TABLE_SMALL`` is set; otherwise this is the production fp32 table
    and its scalars, untouched.
    """
    se = desc.se_atten
    packed = _small_route(desc)
    if packed is not None:
        info = [float(v) for v in se.compress_small_info[0].tolist()]
        return packed, tuple(info[:_INFO_FIELDS])
    info_holder = getattr(desc, "compress_info", None)
    if info_holder is None:
        info_holder = se.compress_info
    info = [float(v) for v in info_holder[0].tolist()]
    return _production_table(desc), tuple(info[:_INFO_FIELDS])


def build_small_table(
    table: torch.Tensor,
    info: list[float] | tuple[float, ...],
    coarsen: int = 16,
    width: int | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Build the packed small table of a production table.

    Parameters
    ----------
    table
        Production fp32 rows ``(S, 6 * W)``.
    info
        Production ``compress_info``.
    coarsen
        Segment coarsening factor (16/16 by default).
    width
        Zero-pad the channels to this bucket width before packing (the
        kernel instantiation width); ``None`` keeps the natural width.

    Returns
    -------
    packed
        ``(S', 16 * width)`` uint8 rows on the device of ``table``.
    small_info
        The extended info list of :func:`rebuild_small_table`.
    """
    coeff, small_info = rebuild_small_table(table, info, coarsen=coarsen)
    natural = coeff.shape[1] // 6
    if width is not None and width > natural:
        pad = width - natural
        coeff = torch.nn.functional.pad(
            coeff.reshape(coeff.shape[0], natural, 6), (0, 0, 0, pad)
        ).reshape(coeff.shape[0], -1)
    return pack_small_table(coeff.to(table.device)), small_info


def attach_small_table(desc: Any, coarsen: int = 16) -> bool:
    """Derive and attach the small table to a descriptor in place.

    The descriptor keeps its production ``compress_data`` / ``compress_info``
    untouched -- every existing path (eager tabulate fusion, CPU reference,
    legacy scans) reads those -- and gains ``se_atten.compress_small_data``
    (one packed uint8 row set, CPU) and ``se_atten.compress_small_info``
    (the extended scalars). The trace-time route
    (:func:`resolve_compress_table`) picks them up under ``DP_TABLE_SMALL``.
    """
    se = desc.se_atten
    if not getattr(desc, "compress", False) or not getattr(se, "compress_data", None):
        return False
    table = se.compress_data[0].detach().cpu().contiguous()
    info = [float(v) for v in desc.compress_info[0].tolist()]
    packed, small_info = build_small_table(table, info, coarsen=coarsen)
    se.compress_small_data = [packed]
    se.compress_small_info = [
        torch.tensor(small_info, dtype=torch.float64, device=packed.device)
    ]
    return True


def small_table_artifact_fields(desc: Any) -> dict[str, Any]:
    """The serialized ``compress['@variables']`` fields of the small table.

    Artifact metadata for re-exports: the packed rows (as a flat int list; a
    reader rebuilds the uint8 buffer from it) and the extended info carrying
    the format flag. Empty dict when the descriptor did not opt in.
    """
    se = desc.se_atten
    small = getattr(se, "compress_small_data", None)
    if small is None or not len(small) or not small[0].numel():
        return {}
    packed = small[0].detach().cpu().contiguous()
    info = [float(v) for v in se.compress_small_info[0].tolist()]
    return {
        "compress_small_data": packed.reshape(-1).tolist(),
        "compress_small_info": [info],
    }


def compress_table_segments(desc: Any) -> tuple[float, ...]:
    """The segment scalars of whichever table the resolver serves.

    ``(lower, upper, table_max, stride0, stride1)`` -- the coarser grid of
    the small table under the route, the production grid otherwise. The
    op-call wrappers read it with proxy tracing disabled so make_fx bakes
    plain floats.
    """
    return resolve_compress_table(desc)[1]


def _fit_small_rows(
    value: torch.Tensor,
    slope: torch.Tensor,
    curvature: torch.Tensor,
    m0: int,
    m1: int,
    info: list[float] | tuple[float, ...],
    coarsen_note: str,
) -> tuple[torch.Tensor, list[float]]:
    """Assemble the coarsened coefficient rows from coarse-knot Hermite data."""
    lower, upper, table_max = float(info[0]), float(info[1]), float(info[2])
    check = int(info[5]) if len(info) > _INFO_FIELDS else -1

    def segment_rows(
        v: torch.Tensor, s: torch.Tensor, a: torch.Tensor, h: float
    ) -> torch.Tensor:
        v0, s0, a0 = v[:-1], s[:-1], a[:-1]
        v1, s1, a1 = v[1:], s[1:], a[1:]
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
            device=value.device,
        )
        c345 = torch.einsum("ij,jkw->ikw", torch.linalg.inv(matrix), rhs)
        return torch.stack([v0, s0, 0.5 * a0, c345[0], c345[1], c345[2]], dim=-1)

    rows = torch.cat(
        [
            segment_rows(
                value[: m0 + 1],
                slope[: m0 + 1],
                curvature[: m0 + 1],
                (upper - lower) / m0,
            ),
            segment_rows(
                value[m0:], slope[m0:], curvature[m0:], (table_max - upper) / m1
            ),
        ],
        dim=0,
    )
    small_info = [
        lower,
        upper,
        table_max,
        (upper - lower) / m0,
        (table_max - upper) / m1,
        float(check),
        float(SMALL_TABLE_FORMAT),
        float(info[3]),
        float(info[4]),
    ]
    del coarsen_note
    return rows.reshape(rows.shape[0], -1), small_info


def small_table_from_net(
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    info: list[float] | tuple[float, ...],
    coarsen: int = 16,
) -> tuple[torch.Tensor, list[float]]:
    """Rebuild the small table with knots from the analytic embedding net.

    The criteria measured this path at 1.5e-6 end to end (better than the
    production fp32 table's 7.8e-6): the coarse knots' values, slopes, and
    curvatures come from the network itself -- a three-layer tanh stack
    with equal-width residual skips, exactly the ``filter_net`` of the
    compressed strip DPA1 -- so no fp32 table rounding enters the fit.

    ``weights`` / ``biases`` are the ``w``/``b`` of the three layers
    (``1xH``, ``HxH``, ``HxW``).
    """
    lower, upper, table_max = float(info[0]), float(info[1]), float(info[2])
    w0, w1, w2 = (torch.as_tensor(w, dtype=torch.float64) for w in weights)
    b0, b1, b2 = (torch.as_tensor(b, dtype=torch.float64) for b in biases)
    segments = round((upper - lower) / float(info[3])) + round(
        (table_max - upper) / float(info[4])
    )
    n0 = round((upper - lower) / float(info[3]))
    n1 = segments - n0
    m0 = max(1, -(-n0 // coarsen))
    m1 = max(1, -(-n1 // coarsen))
    net_device = weights[0].device
    fine = (
        lower
        + (upper - lower)
        * torch.arange(m0 + 1, dtype=torch.float64, device=net_device)
        / m0
    )
    coarse = (
        upper
        + (table_max - upper)
        * torch.arange(m1 + 1, dtype=torch.float64, device=net_device)
        / m1
    )
    knots = torch.cat([fine, coarse[1:]])
    x = knots.unsqueeze(-1)
    h1 = torch.tanh(x @ w0 + b0)
    a2 = torch.tanh(h1 @ w1 + b1)
    h2 = a2 + h1
    a3 = torch.tanh(h2 @ w2 + b2)
    value = a3 + h2
    d1, d2, d3 = 1 - h1 * h1, 1 - a2 * a2, 1 - a3 * a3
    dh1 = d1 * w0[0][None, :]
    d2h1 = (-2 * h1 * d1) * (w0[0] * w0[0])[None, :]
    dt2 = dh1 @ w1
    dt2xx = d2h1 @ w1
    dh2 = dt2 * d2 + dh1
    d2h2 = (d2 * dt2xx - 2 * a2 * d2 * dt2 * dt2) + d2h1
    dt3 = dh2 @ w2
    dt3xx = d2h2 @ w2
    slope = dt3 * d3 + dh2
    curvature = (d3 * dt3xx - 2 * a3 * d3 * dt3 * dt3) + d2h2
    return _fit_small_rows(value, slope, curvature, m0, m1, info, "net-sourced knots")
