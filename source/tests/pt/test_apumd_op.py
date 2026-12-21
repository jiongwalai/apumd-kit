# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.pt.apumd.utils.network import (
    FLT_MASK,
    _matmul_fitnet_np,
    _matmul_flt2fix_np,
    _matmul_flt_np,
    _split_flt_scalar,
    _find_max_expo_1d,
    _flt_np,
    NBIT_CUTF,
    NBIT_FLTF,
    flt_apumd,
    map_flt_apumd,
    qf,
    quantize_apumd,
    tanh4_flt_apumd,
)

pytestmark = pytest.mark.usefixtures("apumd_runtime")


def test_qf_matches_reference():
    x = torch.tensor([1.23456789], dtype=torch.float64)
    y = qf(x, 14)
    ref = np.floor(1.23456789 * (2**14)) / (2**14)
    np.testing.assert_allclose(y.detach().cpu().numpy(), [ref], rtol=0.0, atol=1e-12)


def test_quantize_nbit_negative_bypass():
    x = torch.tensor([1.23, -4.56], dtype=torch.float64)
    y = quantize_apumd(x, 0, -1, 23, 23)
    np.testing.assert_allclose(
        y.detach().cpu().numpy(), x.detach().cpu().numpy(), atol=0.0
    )


def test_flt_low_32_bits_cleared():
    x = torch.tensor([1.23456789012345], dtype=torch.float64)
    y = flt_apumd(x).detach().cpu().numpy().astype(np.float64)
    y_i = y.view(np.uint64)
    x_i = x.detach().cpu().numpy().astype(np.float64).view(np.uint64)
    assert int(y_i[0]) == int(x_i[0] & np.uint64(FLT_MASK))


def test_tanh4_flt_forward_quantized_path():
    x = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    y = tanh4_flt_apumd(x)
    # Saturation and odd symmetry checks from C++ behavior.
    np.testing.assert_allclose(y[0].item(), -1.0, atol=1e-12)
    np.testing.assert_allclose(y[-1].item(), 1.0, atol=1e-12)
    np.testing.assert_allclose(y[3].item(), 0.0, atol=1e-12)
    np.testing.assert_allclose(y[2].item(), -y[4].item(), atol=1e-10)


def test_map_segment_reverse_override():
    # Two overlapping segments, lower segment (index 0) should override because traversal is reversed.
    x = torch.tensor([[0.5]], dtype=torch.float64)
    # M = 1 -> table columns [a,b,c,d]
    table = torch.tensor(
        [
            [0.0, 0.0, 0.0, 3.0],  # idx 0 -> output 3
            [0.0, 0.0, 0.0, 9.0],  # idx 1 -> output 9
        ],
        dtype=torch.float64,
    )
    table_grad = torch.zeros_like(table)
    # seg0: [0,1], dx=1, N0=0, N1=1 ; seg1: [0,1], dx=1, N0=1, N1=2
    table_info = torch.tensor(
        [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0], dtype=torch.float64
    )
    y = map_flt_apumd(x, table, table_grad, table_info)
    np.testing.assert_allclose(y.detach().cpu().numpy()[0, 0, 0], 3.0, atol=1e-12)


def _matmul_fitnet_np_ref(
    x_np: np.ndarray, w_np: np.ndarray, nbitx: int, nbitw: int, normw: int
):
    x_np = x_np.astype(np.float64, copy=False)
    w_np = w_np.astype(np.float64, copy=False)
    N, M = x_np.shape
    K = w_np.shape[1]
    y = np.zeros((N, K), dtype=np.float64)
    precw = 2.0**nbitw
    div_precw = 1.0 / precw
    precx = 2.0**nbitx
    div_precx = 1.0 / precx

    def _find_max_expo_1d(arr):
        max_expo = -100
        for v in arr.reshape(-1):
            xi = np.asarray(v, dtype=np.float64).view(np.int64).item()
            expo = ((xi >> 52) & 0x7FF) - 1023
            if expo > max_expo:
                max_expo = expo
        return int(max_expo)

    expo_maxs = np.zeros((K,), dtype=np.int64)
    if normw == 0:
        expo_maxs[:] = _find_max_expo_1d(w_np.reshape(-1))
    else:
        for kk in range(K):
            expo_maxs[kk] = _find_max_expo_1d(w_np[:, kk])
    for kk in range(K):
        expo_max = int(expo_maxs[kk])
        prec = 2.0**expo_max
        div_prec = 1.0 / prec
        for ii in range(N):
            s = 0.0
            for jj in range(M):
                wjk = np.floor(w_np[jj, kk] * div_prec * precw) * div_precw
                xij = np.floor(x_np[ii, jj] * precx) * div_precx
                s += xij * wjk
            y[ii, kk] = np.floor(s * prec * precx) * div_precx
    return y


def test_matmul_fitnet_vectorized_matches_reference():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(17, 23))
    w = rng.normal(size=(23, 11))
    for normw in (0, 1):
        y_ref = _matmul_fitnet_np_ref(x, w, 23, 18, normw)
        y_new = _matmul_fitnet_np(x, w, 23, 18, normw)
        np.testing.assert_allclose(y_new, y_ref, rtol=0.0, atol=0.0)


def _matmul_flt_np_ref(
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
        expo_max1s = np.zeros((N,), dtype=np.int64)
        expo_max2s = np.zeros((K,), dtype=np.int64)
        if (normx & 0x0F) == 0:
            expo_max1s[:] = _find_max_expo_1d(x_np[hh].reshape(-1))
        else:
            for ii in range(N):
                expo_max1s[ii] = _find_max_expo_1d(x_np[hh, ii, :])
        if (normw & 0x0F) == 0:
            expo_max2s[:] = _find_max_expo_1d(w_np[hh].reshape(-1))
        else:
            for kk in range(K):
                expo_max2s[kk] = _find_max_expo_1d(w_np[hh, :, kk])
        for ii in range(N):
            for kk in range(K):
                expo_max1 = int(expo_max1s[ii])
                expo_max2 = int(expo_max2s[kk])
                s = 0
                for jj in range(M):
                    sign1, expo1, mant1 = _split_flt_scalar(float(x_np[hh, ii, jj]))
                    sign2, expo2, mant2 = _split_flt_scalar(float(w_np[hh, jj, kk]))
                    mant1 >>= NBIT_CUTF
                    mant2 >>= NBIT_CUTF
                    mant1 >>= min(63, expo_max1 - expo1)
                    mant2 >>= min(63, expo_max2 - expo2)
                    mant3 = mant1 * mant2
                    mant3 = -mant3 if (sign1 ^ sign2) else mant3
                    s += mant3
                val = np.array(
                    [
                        float(s)
                        * (2.0 ** (expo_max1 + expo_max2 - NBIT_FLTF - NBIT_FLTF))
                    ],
                    dtype=np.float64,
                )
                y[hh, ii, kk] = _flt_np(val)[0]
    return y[0] if squeeze else y


def _matmul_flt2fix_np_ref(x_np: np.ndarray, w_np: np.ndarray, nbit: int) -> np.ndarray:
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
        for ii in range(N):
            for kk in range(K):
                s = 0
                for jj in range(M):
                    sign1, expo1, mant1 = _split_flt_scalar(float(x_np[hh, ii, jj]))
                    sign2, expo2, mant2 = _split_flt_scalar(float(w_np[hh, jj, kk]))
                    mant1 >>= NBIT_CUTF
                    mant2 >>= NBIT_CUTF
                    mant3 = mant1 * mant2
                    expos = expo1 + expo2 - NBIT_FLTF - NBIT_FLTF + nbit
                    if expos > 0:
                        mant3 <<= expos
                    else:
                        mant3 >>= min(63, -expos)
                    mant3 = -mant3 if (sign1 ^ sign2) else mant3
                    s += mant3
                val = np.array([float(s) * (2.0 ** (-nbit))], dtype=np.float64)
                y[hh, ii, kk] = _flt_np(val)[0]
    return y[0] if squeeze else y


def test_matmul_flt_vectorized_matches_reference():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(2, 5, 7))
    w = rng.normal(size=(2, 7, 3))
    y_ref = _matmul_flt_np_ref(x, w, 1, 1)
    y_new = _matmul_flt_np(x, w, 1, 1)
    np.testing.assert_allclose(y_new, y_ref, rtol=0.0, atol=0.0)


def test_matmul_flt2fix_vectorized_matches_reference():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(2, 4, 6))
    w = rng.normal(size=(2, 6, 5))
    y_ref = _matmul_flt2fix_np_ref(x, w, 23)
    y_new = _matmul_flt2fix_np(x, w, 23)
    np.testing.assert_allclose(y_new, y_ref, rtol=0.0, atol=1e-5)
