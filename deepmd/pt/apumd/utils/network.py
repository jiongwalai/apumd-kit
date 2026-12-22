# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.autograd import Function


import os as _os

try:
    from deepmd.pt.cxx_op import ENABLE_APUMD_CXX_OP
except ImportError:
    ENABLE_APUMD_CXX_OP = False

# All APUMD C++ ops are now ported; enable by default when the library is
# available.  Set APUMD_USE_CXX=0 to fall back to pure-torch implementations.
_USE_CXX = ENABLE_APUMD_CXX_OP and _os.environ.get("APUMD_USE_CXX", "1") != "0"

# Same constants as source/lib/include/env_mat_apumd.h
NBIT_FLTF = 20
NBIT_CUTF = 52 - NBIT_FLTF
FLT_MASK = np.uint64(0xFFFFFFFF00000000)
MAP_DX_MASK = np.uint64(0xFFFFFFF000000000)

# Torch constants for pure-torch bit operations (signed int64 representation).
# They are created on the cpu on purpose: a module import must not depend on the
# ambient default device (``source/tests/pt/__init__.py`` pins it to a cuda index
# that does not exist); ``.to(x.device)`` moves them where they are needed.
_T_FLT_MASK = torch.tensor(-4294967296, dtype=torch.int64, device="cpu")
_T_MAP_DX_MASK = torch.tensor(-68719476736, dtype=torch.int64, device="cpu")


def _flt_torch(x: torch.Tensor) -> torch.Tensor:
    """FLT_MASK truncation in pure PyTorch (no numpy conversion)."""
    xi = x.to(torch.float64).view(torch.int64)
    xi = xi & _T_FLT_MASK.to(xi.device)
    return xi.view(torch.float64).to(x.dtype)


def _split_flt_torch(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split float64 tensor into sign/exponent/mantissa (pure torch)."""
    xi = x.to(torch.float64).view(torch.int64)
    sign = (xi >> 63) & 0x01
    expo = ((xi >> 52) & 0x7FF) - 1023
    mant = (xi & 0x000FFFFFFFFFFFFF) | 0x0010000000000000
    return sign, expo, mant


def _as_np64(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float64, copy=False)


def _from_np64_ste(ref: torch.Tensor, out_np: np.ndarray) -> torch.Tensor:
    out = torch.tensor(out_np, dtype=ref.dtype, device=ref.device)
    return ref + (out - ref).detach()


def _split_flt_scalar(x: float) -> tuple[int, int, int]:
    xi = np.asarray(x, dtype=np.float64).view(np.int64).item()
    sign = (xi >> 63) & 0x01
    expo = ((xi >> 52) & 0x7FF) - 1023
    mant = (xi & 0x000FFFFFFFFFFFFF) | 0x0010000000000000
    return int(sign), int(expo), int(mant)


def _split_flt_batch(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xi = arr.astype(np.float64, copy=False).view(np.int64)
    sign = ((xi >> 63) & 0x01).astype(np.int64, copy=False)
    expo = (((xi >> 52) & 0x7FF) - 1023).astype(np.int64, copy=False)
    mant = ((xi & 0x000FFFFFFFFFFFFF) | 0x0010000000000000).astype(np.int64, copy=False)
    return sign, expo, mant


def _find_max_expo_1d(arr: np.ndarray) -> int:
    flat = arr.reshape(-1).astype(np.float64, copy=False)
    if flat.size == 0:
        return -100
    xi = flat.view(np.int64)
    expo = ((xi >> 52) & 0x7FF) - 1023
    return int(np.max(expo))


def _flt_np(x_np: np.ndarray) -> np.ndarray:
    xi = x_np.astype(np.float64, copy=True).view(np.uint64)
    xi &= FLT_MASK
    return xi.view(np.float64)


def _mul_scalar(x1: float, x2: float) -> float:
    a = _flt_np(np.array([x1]))[0]
    b = _flt_np(np.array([x2]))[0]
    y = np.array([a * b], dtype=np.float64)
    return _flt_np(y)[0].item()


def _mul_array(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return _flt_np(
        _flt_np(x1.astype(np.float64, copy=False))
        * _flt_np(x2.astype(np.float64, copy=False))
    )


def _add_scalar(x1: float, x2: float) -> float:
    sign1, expo1, mant1 = _split_flt_scalar(x1)
    sign2, expo2, mant2 = _split_flt_scalar(x2)
    mant1 >>= NBIT_CUTF
    mant2 >>= NBIT_CUTF
    if expo1 >= expo2:
        expo3 = expo1
        expos = expo1 - expo2
        expos = 63 if expos > 63 else expos
        mant2 >>= expos
    else:
        expo3 = expo2
        expos = expo2 - expo1
        expos = 63 if expos > 63 else expos
        mant1 >>= expos
    mant1 = -mant1 if sign1 else mant1
    mant2 = -mant2 if sign2 else mant2
    mant3 = mant1 + mant2
    y = np.array([float(mant3) * (2.0 ** (expo3 - NBIT_FLTF))], dtype=np.float64)
    return _flt_np(y)[0].item()


def _add_array(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    x1 = x1.astype(np.float64, copy=False)
    x2 = x2.astype(np.float64, copy=False)
    sign1, expo1, mant1 = _split_flt_batch(x1)
    sign2, expo2, mant2 = _split_flt_batch(x2)
    mant1 = mant1 >> NBIT_CUTF
    mant2 = mant2 >> NBIT_CUTF
    expo3 = np.maximum(expo1, expo2)
    shift1 = np.clip(expo3 - expo1, 0, 63).astype(np.int64, copy=False)
    shift2 = np.clip(expo3 - expo2, 0, 63).astype(np.int64, copy=False)
    mant1 = mant1 >> shift1
    mant2 = mant2 >> shift2
    mant1 = np.where(sign1 != 0, -mant1, mant1)
    mant2 = np.where(sign2 != 0, -mant2, mant2)
    mant3 = mant1 + mant2
    y = mant3.astype(np.float64) * np.power(2.0, (expo3 - NBIT_FLTF).astype(np.float64))
    return _flt_np(y)


def _dotmul_scalar(x1: np.ndarray, x2: np.ndarray) -> float:
    expo_max1 = _find_max_expo_1d(x1)
    expo_max2 = _find_max_expo_1d(x2)
    s = 0
    for a, b in zip(x1.reshape(-1), x2.reshape(-1)):
        sign1, expo1, mant1 = _split_flt_scalar(float(a))
        sign2, expo2, mant2 = _split_flt_scalar(float(b))
        mant1 >>= NBIT_CUTF
        mant2 >>= NBIT_CUTF
        expos = expo_max1 - expo1
        expos = 63 if expos > 63 else expos
        mant1 >>= expos
        expos = expo_max2 - expo2
        expos = 63 if expos > 63 else expos
        mant2 >>= expos
        mant3 = mant1 * mant2
        mant3 = -mant3 if (sign1 ^ sign2) else mant3
        s += mant3
    y = np.array(
        [float(s) * (2.0 ** (expo_max1 + expo_max2 - NBIT_FLTF - NBIT_FLTF))],
        dtype=np.float64,
    )
    return _flt_np(y)[0].item()


def _matmul_flt_np(
    x_np: np.ndarray, w_np: np.ndarray, normx: int, normw: int
) -> np.ndarray:
    if x_np.ndim == 2:
        x_np = x_np[None, ...]
        w_np = w_np[None, ...]
        squeeze = True
    else:
        squeeze = False
    H, N, M = x_np.shape
    K = w_np.shape[2]
    y = np.zeros((H, N, K), dtype=np.float64)
    for hh in range(H):
        sign_x, expo_x, mant_x = _split_flt_batch(x_np[hh])
        sign_w, expo_w, mant_w = _split_flt_batch(w_np[hh])
        if (normx & 0x0F) == 0:
            expo_max1s = np.full((N,), int(np.max(expo_x)), dtype=np.int64)
        else:
            expo_max1s = np.max(expo_x, axis=1).astype(np.int64, copy=False)
        if (normw & 0x0F) == 0:
            expo_max2s = np.full((K,), int(np.max(expo_w)), dtype=np.int64)
        else:
            expo_max2s = np.max(expo_w, axis=0).astype(np.int64, copy=False)
        mant_x = mant_x >> NBIT_CUTF
        mant_w = mant_w >> NBIT_CUTF
        shift_x = np.clip(expo_max1s[:, None] - expo_x, 0, 63).astype(
            np.int64, copy=False
        )
        shift_w = np.clip(expo_max2s[None, :] - expo_w, 0, 63).astype(
            np.int64, copy=False
        )
        mant_x = mant_x >> shift_x
        mant_w = mant_w >> shift_w
        sx = np.where(sign_x != 0, -mant_x, mant_x).astype(np.int64, copy=False)
        sw = np.where(sign_w != 0, -mant_w, mant_w).astype(np.int64, copy=False)
        s = sx @ sw
        scale = np.power(
            2.0,
            (expo_max1s[:, None] + expo_max2s[None, :] - NBIT_FLTF - NBIT_FLTF).astype(
                np.float64
            ),
        )
        y[hh] = _flt_np(s.astype(np.float64) * scale)
    return y[0] if squeeze else y


def _matmul_fitnet_np(
    x_np: np.ndarray, w_np: np.ndarray, nbitx: int, nbitw: int, normw: int
) -> np.ndarray:
    # Flatten batch dims if x_np has more than 2 dims
    orig_shape = x_np.shape
    if x_np.ndim > 2:
        x_np = x_np.reshape(-1, x_np.shape[-1])
    K = w_np.shape[1]
    precw = 2.0**nbitw
    div_precw = 1.0 / precw
    precx = 2.0**nbitx
    div_precx = 1.0 / precx
    x_np = x_np.astype(np.float64, copy=False)
    w_np = w_np.astype(np.float64, copy=False)
    if normw == 0:
        expo_max = _find_max_expo_1d(w_np.reshape(-1))
        prec_vec = np.full((K,), 2.0**expo_max, dtype=np.float64)
        w_q = np.floor(w_np * (1.0 / prec_vec[None, :]) * precw) * div_precw
    else:
        _, expo_w, _ = _split_flt_batch(w_np)
        expo_maxs = np.max(expo_w, axis=0).astype(np.int64, copy=False)
        prec_vec = 2.0**expo_maxs
        w_q = np.floor(w_np * (1.0 / prec_vec[None, :]) * precw) * div_precw
    x_q = np.floor(x_np * precx) * div_precx
    y = x_q @ w_q
    y = np.floor(y * prec_vec[None, :] * precx) * div_precx
    # Restore original batch shape if needed
    if len(orig_shape) > 2:
        y = y.reshape(*orig_shape[:-1], y.shape[-1])
    return y.astype(np.float64, copy=False)


def _matmul_flt2fix_np(x_np: np.ndarray, w_np: np.ndarray, nbit: int) -> np.ndarray:
    if x_np.ndim == 2:
        x_np = x_np[None, ...]
        w_np = w_np[None, ...]
        squeeze = True
    else:
        squeeze = False
    H, N, M = x_np.shape
    K = w_np.shape[2]
    y = np.zeros((H, N, K), dtype=np.float64)
    # Process in chunks to avoid OOM on large [N, M, K] intermediates
    _CHUNK = max(1, min(N, 256 * 32 * 8 // max(M * K, 1)))
    for hh in range(H):
        sign_w, expo_w, mant_w = _split_flt_batch(w_np[hh])
        mant_w = mant_w >> NBIT_CUTF
        for n0 in range(0, N, _CHUNK):
            n1 = min(n0 + _CHUNK, N)
            sign_x, expo_x, mant_x = _split_flt_batch(x_np[hh, n0:n1])
            mant_x = mant_x >> NBIT_CUTF
            expos = (
                expo_x[:, :, None]
                + expo_w[None, :, :]
                - NBIT_FLTF
                - NBIT_FLTF
                + int(nbit)
            )
            prod = mant_x[:, :, None] * mant_w[None, :, :]
            pos = expos > 0
            pos_shift = np.clip(expos, 0, 63).astype(np.int64, copy=False)
            neg_shift = np.clip(-expos, 0, 63).astype(np.int64, copy=False)
            term = np.where(
                pos, np.left_shift(prod, pos_shift), np.right_shift(prod, neg_shift)
            )
            sign_prod = (sign_x[:, :, None] ^ sign_w[None, :, :]) != 0
            term = np.where(sign_prod, -term, term)
            s = np.sum(term, axis=1)
            y[hh, n0:n1] = _flt_np(s.astype(np.float64) * (2.0 ** (-nbit)))
    return y[0] if squeeze else y


class QuantizeFloorSTE(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, nbit: int) -> torch.Tensor:
        if nbit < 0:
            return x
        prec = 2**nbit
        return torch.floor(x * prec) / prec

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output, None


class QuantizeRoundSTE(Function):
    @staticmethod
    def forward(ctx, x, nbit):
        if nbit < 0:
            return x
        prec = 2**nbit
        return torch.round(x * prec) / prec

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def qf(x: torch.Tensor, nbit: int) -> torch.Tensor:
    return QuantizeFloorSTE.apply(x, nbit)


def qr(x: torch.Tensor, nbit: int) -> torch.Tensor:
    return QuantizeRoundSTE.apply(x, nbit)


class FltApumd(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        if _USE_CXX:
            return torch.ops.deepmd_apumd.flt(x)
        return _flt_torch(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        # Force and virial losses differentiate this gradient again. Keep
        # truncation inside the autograd function so its bit views do not
        # detach the coordinate derivatives from the fitting parameters.
        return flt_apumd(grad_output)


def flt_apumd(x: torch.Tensor) -> torch.Tensor:
    return FltApumd.apply(x)


class QuantizeApumd(Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        isround: bool,
        nbit1: int,
        nbit2: int,
        nbit3: int,
    ) -> torch.Tensor:
        ctx.isround = int(isround)
        ctx.nbit1 = int(nbit1)
        ctx.nbit2 = int(nbit2)
        ctx.nbit3 = int(nbit3)
        if _USE_CXX:
            return torch.ops.deepmd_apumd.quantize(
                x, int(isround), int(nbit1), int(nbit2), int(nbit3)
            )
        if int(nbit1) < 0:
            return x
        prec = 2 ** int(nbit1)
        if int(isround):
            return torch.round(x * prec) / prec
        return torch.floor(x * prec) / prec

    @staticmethod
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None]:
        return (
            quantize_apumd(grad, ctx.isround, ctx.nbit2, ctx.nbit3, ctx.nbit1),
            None,
            None,
            None,
            None,
        )


def quantize_apumd(
    x: torch.Tensor, isround: bool, nbit1: int, nbit2: int, nbit3: int
) -> torch.Tensor:
    return QuantizeApumd.apply(x, isround, nbit1, nbit2, nbit3)


def _map_flt_forward_np(
    x_np: np.ndarray, table_np: np.ndarray, table_info_np: np.ndarray
) -> np.ndarray:
    info = table_info_np.reshape(-1, 5)
    N, D = x_np.shape
    M = table_np.shape[1] // 4
    y = np.zeros((N, D, M), dtype=np.float64)
    xf = x_np.reshape(-1)
    yf = y.reshape(-1, M)
    for ss in range(info.shape[0] - 1, -1, -1):
        x0, x1, dx, N0, N1 = info[ss]
        N0 = int(N0)
        N1 = int(N1)
        dN = N1 - N0
        mask = (xf >= x0) & (xf <= x1)
        if not np.any(mask):
            continue
        xx = xf[mask] - x0
        idxf = np.floor(xx / dx)
        idxf = np.clip(idxf, 0, dN - 1)
        xx = xx - idxf * dx
        idx = idxf.astype(np.int64) + N0
        xx_m = xx.astype(np.float64, copy=False).view(np.uint64)
        xx_m &= MAP_DX_MASK
        xx = xx_m.view(np.float64)

        rows = table_np[idx]
        a = rows[:, 0::4]
        b = rows[:, 1::4]
        c = rows[:, 2::4]
        d = rows[:, 3::4]
        xx2 = xx[:, None]
        t = _mul_array(a, xx2)
        t = _add_array(b, t)
        t = _mul_array(t, xx2)
        t = _add_array(c, t)
        t = _mul_array(t, xx2)
        t = _add_array(d, t)
        yf[np.where(mask)[0]] = t
    return y


def _map_flt_forward_torch(
    x: torch.Tensor, table: torch.Tensor, table_info: torch.Tensor
) -> torch.Tensor:
    """Pure-torch map table lookup with cubic interpolation using APUMD bit-level ops."""
    x64 = x.to(torch.float64)
    table64 = table.to(torch.float64)
    info = table_info.to(torch.float64).reshape(-1, 5)
    N, D = x64.shape
    M = table64.shape[1] // 4
    y = torch.zeros((N * D, M), dtype=torch.float64, device=x.device)
    xf = x64.reshape(-1)
    mask_device = _T_MAP_DX_MASK.to(x.device)
    flt_mask_device = _T_FLT_MASK.to(x.device)
    for ss in range(info.shape[0] - 1, -1, -1):
        x0 = info[ss, 0].item()
        x1 = info[ss, 1].item()
        dx = info[ss, 2].item()
        N0 = int(info[ss, 3].item())
        N1 = int(info[ss, 4].item())
        dN = N1 - N0
        mask = (xf >= x0) & (xf <= x1)
        if not mask.any():
            continue
        xx = xf[mask] - x0
        idxf = torch.floor(xx / dx)
        idxf = torch.clamp(idxf, 0, dN - 1)
        xx = xx - idxf * dx
        idx = idxf.to(torch.int64) + N0
        # MAP_DX_MASK truncation
        xx_i = xx.view(torch.int64) & mask_device
        xx = xx_i.view(torch.float64)
        rows = table64[idx]
        a = rows[:, 0::4]
        b = rows[:, 1::4]
        c = rows[:, 2::4]
        d = rows[:, 3::4]
        xx2 = xx[:, None]

        # Horner: d + xx*(c + xx*(b + xx*a)) with flt_apumd mul/add
        def _flt(v):
            return (v.view(torch.int64) & flt_mask_device).view(torch.float64)

        def _mul(u, v):
            return _flt(_flt(u) * _flt(v))

        def _add(u, v):
            s1, e1, m1 = _split_flt_torch(u)
            s2, e2, m2 = _split_flt_torch(v)
            m1 = m1 >> NBIT_CUTF
            m2 = m2 >> NBIT_CUTF
            e3 = torch.maximum(e1, e2)
            m1 = m1 >> torch.clamp(e3 - e1, 0, 63)
            m2 = m2 >> torch.clamp(e3 - e2, 0, 63)
            m1 = torch.where(s1 != 0, -m1, m1)
            m2 = torch.where(s2 != 0, -m2, m2)
            m3 = m1 + m2
            return _flt(
                m3.to(torch.float64)
                * torch.pow(2.0, (e3 - NBIT_FLTF).to(torch.float64))
            )

        t = _mul(a, xx2)
        t = _add(b, t)
        t = _mul(t, xx2)
        t = _add(c, t)
        t = _mul(t, xx2)
        t = _add(d, t)
        y[torch.where(mask)[0]] = t
    return y.reshape(N, D, M).to(x.dtype)


class MapFltApumd(Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        table: torch.Tensor,
        table_grad: torch.Tensor,
        table_info: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, table_grad, table_info)
        if _USE_CXX:
            return torch.ops.deepmd_apumd.map_flt(x, table, table_grad, table_info)
        return _map_flt_forward_torch(x, table, table_info)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        x, table_grad, table_info = ctx.saved_tensors
        dydx = _map_flt_forward_torch(x, table_grad, table_info)
        dx = (dydx * grad_output).sum(dim=-1)
        return dx.reshape_as(x), None, None, None


def map_flt_apumd(
    x: torch.Tensor,
    table: torch.Tensor,
    table_grad: torch.Tensor,
    table_info: torch.Tensor,
) -> torch.Tensor:
    return MapFltApumd.apply(x, table, table_grad, table_info)


class MulFltApumd(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        if _USE_CXX:
            return torch.ops.deepmd_apumd.mul(x, w)
        return _flt_torch(_flt_torch(x) * _flt_torch(w))

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, w = ctx.saved_tensors
        if x.shape[-1] == w.shape[-1]:
            dx = mul_flt_apumd(w, grad)
            dw = mul_flt_apumd(x, grad)
        else:
            dx = dotmul_flt_apumd(w, grad)
            dw = mul_flt_apumd(x, grad)
        return dx, dw


def mul_flt_apumd(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return MulFltApumd.apply(x, w)


class DotmulFltApumd(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        if _USE_CXX:
            return torch.ops.deepmd_apumd.dotmul(x, w)
        pre_shape = x.shape[:-1]
        M = x.shape[-1]
        x2 = x.to(torch.float64).reshape(-1, M)
        w2 = w.to(torch.float64).reshape(-1, M)
        sign1, expo1, mant1 = _split_flt_torch(x2)
        sign2, expo2, mant2 = _split_flt_torch(w2)
        expo_max1 = expo1.max(dim=1).values
        expo_max2 = expo2.max(dim=1).values
        mant1 = mant1 >> NBIT_CUTF
        mant2 = mant2 >> NBIT_CUTF
        shift1 = torch.clamp(expo_max1[:, None] - expo1, 0, 63)
        shift2 = torch.clamp(expo_max2[:, None] - expo2, 0, 63)
        mant1 = mant1 >> shift1
        mant2 = mant2 >> shift2
        prod = mant1 * mant2
        prod = torch.where((sign1 ^ sign2) != 0, -prod, prod)
        s = prod.sum(dim=1)
        scale = torch.pow(
            2.0, (expo_max1 + expo_max2 - NBIT_FLTF - NBIT_FLTF).to(torch.float64)
        )
        y = _flt_torch(s.to(torch.float64) * scale).reshape(*pre_shape, 1)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, w = ctx.saved_tensors
        dx = mul_flt_apumd(grad, w)
        dw = mul_flt_apumd(grad, x)
        return dx, dw


def dotmul_flt_apumd(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return DotmulFltApumd.apply(x, w)


class CopyFltApumd(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if _USE_CXX:
            r = torch.ops.deepmd_apumd.copy(x)
            return r[0], r[1]
        return x.clone(), x.clone()

    @staticmethod
    def backward(ctx: Any, grad1: torch.Tensor, grad2: torch.Tensor) -> torch.Tensor:
        return add_flt_apumd(grad1, grad2)


def copy_flt_apumd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return CopyFltApumd.apply(x)


def _add_torch(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Pure-torch APUMD add (exponent-aligned integer addition)."""
    x1_64 = x1.to(torch.float64)
    x2_64 = x2.to(torch.float64)
    sign1, expo1, mant1 = _split_flt_torch(x1_64)
    sign2, expo2, mant2 = _split_flt_torch(x2_64)
    mant1 = mant1 >> NBIT_CUTF
    mant2 = mant2 >> NBIT_CUTF
    expo3 = torch.maximum(expo1, expo2)
    shift1 = torch.clamp(expo3 - expo1, 0, 63)
    shift2 = torch.clamp(expo3 - expo2, 0, 63)
    mant1 = mant1 >> shift1
    mant2 = mant2 >> shift2
    mant1 = torch.where(sign1 != 0, -mant1, mant1)
    mant2 = torch.where(sign2 != 0, -mant2, mant2)
    mant3 = mant1 + mant2
    y = mant3.to(torch.float64) * torch.pow(2.0, (expo3 - NBIT_FLTF).to(torch.float64))
    return _flt_torch(y).to(x1.dtype)


class AddFltApumd(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if _USE_CXX:
            return torch.ops.deepmd_apumd.add(x, w)
        return _add_torch(x, w)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dx = flt_apumd(grad)
        return dx, dx


def add_flt_apumd(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return AddFltApumd.apply(x, y)


def _matmul_flt_torch(
    x: torch.Tensor, w: torch.Tensor, normx: int, normw: int
) -> torch.Tensor:
    """Pure-torch matmul_flt_apumd."""
    orig_dtype = x.dtype
    x64 = x.to(torch.float64)
    w64 = w.to(torch.float64)
    if x64.ndim == 2:
        x64 = x64.unsqueeze(0)
        w64 = w64.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    H, N, M = x64.shape
    K = w64.shape[2]
    y = torch.zeros((H, N, K), dtype=torch.float64, device=x.device)
    for hh in range(H):
        sign_x, expo_x, mant_x = _split_flt_torch(x64[hh])
        sign_w, expo_w, mant_w = _split_flt_torch(w64[hh])
        if (normx & 0x0F) == 0:
            expo_max1s = torch.full(
                (N,), int(expo_x.max().item()), dtype=torch.int64, device=x.device
            )
        else:
            expo_max1s = expo_x.max(dim=1).values
        if (normw & 0x0F) == 0:
            expo_max2s = torch.full(
                (K,), int(expo_w.max().item()), dtype=torch.int64, device=x.device
            )
        else:
            expo_max2s = expo_w.max(dim=0).values
        mant_x = mant_x >> NBIT_CUTF
        mant_w = mant_w >> NBIT_CUTF
        shift_x = torch.clamp(expo_max1s[:, None] - expo_x, 0, 63)
        shift_w = torch.clamp(expo_max2s[None, :] - expo_w, 0, 63)
        mant_x = mant_x >> shift_x
        mant_w = mant_w >> shift_w
        sx = torch.where(sign_x != 0, -mant_x, mant_x)
        sw = torch.where(sign_w != 0, -mant_w, mant_w)
        # CUDA does not support int64 matmul; cast to float64 which has
        # sufficient precision for the truncated mantissa values.
        s = (sx.to(torch.float64) @ sw.to(torch.float64)).to(torch.int64)
        scale = torch.pow(
            2.0,
            (expo_max1s[:, None] + expo_max2s[None, :] - NBIT_FLTF - NBIT_FLTF).to(
                torch.float64
            ),
        )
        y[hh] = _flt_torch(s.to(torch.float64) * scale)
    return (y[0] if squeeze else y).to(orig_dtype)


class MatmulFltApumd(Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor,
        normx: int,
        normw: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        ctx.normx = int(normx)
        ctx.normw = int(normw)
        if _USE_CXX:
            return torch.ops.deepmd_apumd.matmul_flt(x, w, int(normx), int(normw))
        return _matmul_flt_torch(x, w, int(normx), int(normw))

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        x_t = x.transpose(-1, -2)
        w_t = w.transpose(-1, -2)
        modex = (ctx.normx >> 4) & 15
        modew = (ctx.normw >> 4) & 15
        if modex:
            dx = matmul_flt2fix_apumd(grad, w_t, 23)
        else:
            dx = matmul_flt_apumd(grad, w_t, ctx.normx, ctx.normw)
        if modew:
            dw = matmul_flt2fix_apumd(x_t, grad, 23)
        else:
            dw = matmul_flt_apumd(x_t, grad, 1, ctx.normx)
        return dx.reshape_as(x), dw.reshape_as(w), None, None


def matmul_flt_apumd(
    x: torch.Tensor, w: torch.Tensor, normx: int, normw: int
) -> torch.Tensor:
    return MatmulFltApumd.apply(x, w, normx, normw)


def _matmul_flt2fix_torch(x: torch.Tensor, w: torch.Tensor, nbit: int) -> torch.Tensor:
    """Pure-torch matmul_flt2fix_apumd."""
    orig_dtype = x.dtype
    x64 = x.to(torch.float64)
    w64 = w.to(torch.float64)
    if x64.ndim == 2:
        x64 = x64.unsqueeze(0)
        w64 = w64.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    H, N, M = x64.shape
    K = w64.shape[2]
    y = torch.zeros((H, N, K), dtype=torch.float64, device=x.device)
    _CHUNK = max(1, min(N, 256 * 32 * 8 // max(M * K, 1)))
    for hh in range(H):
        sign_w, expo_w, mant_w = _split_flt_torch(w64[hh])
        mant_w = mant_w >> NBIT_CUTF
        for n0 in range(0, N, _CHUNK):
            n1 = min(n0 + _CHUNK, N)
            sign_x, expo_x, mant_x = _split_flt_torch(x64[hh, n0:n1])
            mant_x = mant_x >> NBIT_CUTF
            expos = (
                expo_x[:, :, None]
                + expo_w[None, :, :]
                - NBIT_FLTF
                - NBIT_FLTF
                + int(nbit)
            )
            prod = mant_x[:, :, None] * mant_w[None, :, :]
            pos = expos > 0
            pos_shift = torch.clamp(expos, 0, 63)
            neg_shift = torch.clamp(-expos, 0, 63)
            term = torch.where(
                pos, torch.bitwise_left_shift(prod, pos_shift), prod >> neg_shift
            )
            sign_prod = (sign_x[:, :, None] ^ sign_w[None, :, :]) != 0
            term = torch.where(sign_prod, -term, term)
            s = term.sum(dim=1)
            y[hh, n0:n1] = _flt_torch(s.to(torch.float64) * (2.0 ** (-nbit)))
    return (y[0] if squeeze else y).to(orig_dtype)


class MatmulFlt2fixApumd(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor, nbit: int) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        if _USE_CXX:
            return torch.ops.deepmd_apumd.matmul_flt2fix(x, w, int(nbit))
        return _matmul_flt2fix_torch(x, w, int(nbit))

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        x_t = x.transpose(-1, -2)
        w_t = w.transpose(-1, -2)
        dx = matmul_flt_apumd(grad, w_t, 1, 1)
        dw = matmul_flt_apumd(x_t, grad, 1, 1)
        return dx.reshape_as(x), dw.reshape_as(w), None


def matmul_flt2fix_apumd(x: torch.Tensor, w: torch.Tensor, nbit: int) -> torch.Tensor:
    return MatmulFlt2fixApumd.apply(x, w, nbit)


def _matmul_fitnet_torch(
    x: torch.Tensor, w: torch.Tensor, nbitx: int, nbitw: int, normw: int
) -> torch.Tensor:
    """Pure-torch matmul_fitnet_apumd."""
    orig_dtype = x.dtype
    x64 = x.to(torch.float64)
    w64 = w.to(torch.float64)
    if x64.ndim > 2:
        batch_shape = x64.shape[:-1]
        x64 = x64.reshape(-1, x64.shape[-1])
    else:
        batch_shape = None
    K = w64.shape[1]
    precw = 2.0**nbitw
    div_precw = 1.0 / precw
    precx = 2.0**nbitx
    div_precx = 1.0 / precx
    if normw == 0:
        _, expo_w, _ = _split_flt_torch(w64)
        expo_max = expo_w.max().item()
        prec_vec = torch.full((K,), 2.0**expo_max, dtype=torch.float64, device=x.device)
    else:
        _, expo_w, _ = _split_flt_torch(w64)
        expo_maxs = expo_w.max(dim=0).values
        prec_vec = torch.pow(2.0, expo_maxs.to(torch.float64))
    w_q = torch.floor(w64 * (1.0 / prec_vec.unsqueeze(0)) * precw) * div_precw
    x_q = torch.floor(x64 * precx) * div_precx
    y = x_q @ w_q
    y = torch.floor(y * prec_vec.unsqueeze(0) * precx) * div_precx
    if batch_shape is not None:
        y = y.reshape(*batch_shape, y.shape[-1])
    return y.to(orig_dtype)


class MatmulFitnetApumd(Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor,
        nbitx: int,
        nbitw: int,
        normw: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        ctx.nbitx = int(nbitx)
        ctx.nbitw = int(nbitw)
        ctx.normw = int(normw)
        if _USE_CXX:
            return torch.ops.deepmd_apumd.matmul_fitnet(
                x, w, int(nbitx), int(nbitw), int(normw)
            )
        return _matmul_fitnet_torch(x, w, int(nbitx), int(nbitw), int(normw))

    @staticmethod
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        x, w = ctx.saved_tensors
        dx = matmul_fitnet_apumd(
            grad, w.transpose(-1, -2), ctx.nbitx, ctx.nbitw, ctx.normw
        )
        dw = torch.matmul(x.transpose(-1, -2), grad)
        return dx, dw, None, None, None


def matmul_fitnet_apumd(
    x: torch.Tensor, w: torch.Tensor, nbitx: int, nbitw: int, normw: int
) -> torch.Tensor:
    return MatmulFitnetApumd.apply(x, w, nbitx, nbitw, normw)


class Tanh4FltApumd(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        if _USE_CXX:
            return torch.ops.deepmd_apumd.tanh4(x)
        prechi = 2**23
        preclo = 2**19
        xa = torch.abs(x)
        xhi = torch.floor(xa * prechi) / prechi
        xlo = torch.floor(xa * preclo) / preclo
        xx = xhi * xlo
        xxhi = torch.floor(xx * prechi) / prechi
        y0 = xxhi * (xxhi * 0.0625 - xhi * 0.25) + xhi
        y = torch.where(xa < 2.0, y0, torch.ones_like(xa))
        y = torch.floor(y * prechi) / prechi
        y = torch.where(x < 0, -y, y)
        return y

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        prechi = 2**23
        preclo = 2**19
        xa = torch.abs(x)
        xc = torch.clamp(xa, 0, 2)
        xhi = xc + (torch.floor(xc * prechi) / prechi - xc).detach()
        xlo = xc + (torch.floor(xc * preclo) / preclo - xc).detach()
        xx = xhi * xlo
        xxlo = xx + (torch.floor(xx * preclo) / preclo - xx).detach()
        dydx = xxlo * (xhi / 4 - 3 / 4) + 1
        dydxlo = dydx + (torch.floor(dydx * preclo) / preclo - dydx).detach()
        gradhi = grad + (torch.floor(grad * prechi) / prechi - grad).detach()
        dx = dydxlo * gradhi
        dx = dx + (torch.floor(dx * prechi) / prechi - dx).detach()
        return dx


def tanh4_flt_apumd(x: torch.Tensor) -> torch.Tensor:
    return Tanh4FltApumd.apply(x)


def tanh4(x: torch.Tensor) -> torch.Tensor:
    # Keep the linear term signed so autograd sees tanh4'(0) = 1.
    xclp = torch.clamp(x, -2, 2)
    xabs = torch.abs(xclp)
    return xclp + torch.sign(xclp) * (
        (1.0 / 16.0) * xabs.pow(4) - (1.0 / 4.0) * xabs.pow(3)
    )
