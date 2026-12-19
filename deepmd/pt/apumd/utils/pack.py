# SPDX-License-Identifier: LGPL-3.0-or-later
"""Byte layout helpers of the APUMD device package (``model.pb``).

The layout is authoritative from the frozen TF implementation
(``deepmd/tf/apumd/entrypoints/wrap.py``); every helper here is a line by line
port so that the very same ``config.npy`` + ``weight.npy`` + ``map.npy``
produces byte identical ``model.pb`` on both backends.

The helpers are deliberately free of torch so the layout can be tested and
inspected without a PyTorch installation.
"""

from __future__ import annotations

import logging

import numpy as np

from deepmd.pt.apumd.data.data import (
    jdata_sys,
)
from deepmd.pt.apumd.utils.encode import (
    Encode,
)
from deepmd.pt.apumd.utils.fio import (
    FioTxt,
)

log = logging.getLogger(__name__)

#: bits of one device data row (BRAM word), TF ``wrap_dat`` uses ``nbit = 32``
DATA_NBIT = 32
#: segment id of the extension blocks, TF ``wrap_dat_extend`` ``k2c``
SEG_ID = {"fparam": 1}


def wrap_dat(d: list[str], key: str = "") -> tuple[int, int, list[str]]:
    """Pad a block of hex rows to full 32-bit rows.

    Returns ``(height, width, padded_rows)`` where ``width`` is the row length
    in hex characters *before* padding, exactly like TF ``Wrap.wrap_dat``.
    """
    e = Encode()
    h = len(d)
    w = len(d[0])  # nhex
    w4 = w * 4  # nbit
    w_full = np.ceil(w4 / DATA_NBIT) * DATA_NBIT
    d = e.extend_hex(d, w_full)
    if jdata_sys.get("debug", False):
        log.info("%s: %d x %d bit", key, h, w * 4)
        FioTxt().save(f"apumd/wrap/h{key}.txt", d)
    return h, w, d


def wrap_dat_extend(d: list[str], key: str, nbit: dict) -> list[str]:
    """Prepend a ``[segment_id, height, width]`` header to an extension block.

    TF appends this block *after* the ten regular segments and keeps it out of
    ``size.NH_DATA`` / ``size.NW_DATA``.
    """
    c = SEG_ID[key]
    nbit_head = nbit["NBIT_MODEL_HEAD"]
    h, w, d = wrap_dat(d, key)
    e = Encode()
    bs = [
        e.dec2bin(c, nbit_head)[0],
        e.dec2bin(h, nbit_head)[0],
        e.dec2bin(w, nbit_head)[0],
    ]
    hs = e.bin2hex(bs)
    hs.extend(d)
    return hs


def _flatten_float(value) -> list[np.float64]:
    """Flatten a weight entry into a list of float64 (TF casts to float64)."""
    arr = np.reshape(np.asarray(value, dtype=np.float64), [-1])
    return [np.float64(v) for v in arr]


def _first(value) -> np.float64:
    """``weight[...][0]`` of the TF code, tolerant of 0-d/1-element entries."""
    arr = np.reshape(np.asarray(value, dtype=np.float64), [-1])
    return np.float64(arr[0])


def wrap_fparam(numb_fparam: int, net_size: int, weight: dict) -> list[str]:
    """Encode the ``fparam`` extension segment (TF ``Wrap.wrap_fparam``).

    ``numb_fparam == 0`` still emits the segment: ``d_avg = d_istd = 0`` and a
    ``zeros([0, net_size])`` weight matrix, i.e. two IEEE-754 zeros.  The
    device always finds the segment and never has to special case it.

    For ``numb_fparam > 1`` TF takes element ``[0]`` of the stored statistics,
    so the segment is ``2 + numb_fparam * net_size`` rows and *not*
    ``2 * numb_fparam + numb_fparam * net_size``.  ``model.pb`` is compared
    byte for byte against the TF one, so the same (lossy) rule applies here.
    """
    nf = int(numb_fparam or 0)
    if nf > 0:
        d_avg = _first(weight["fitting_attr.t_fparam_avg"])
        d_istd = _first(weight["fitting_attr.t_fparam_istd"])
        d_w = _flatten_float(weight["layer_0.fweight"])
    else:
        d_avg = np.float64(0.0)
        d_istd = np.float64(0.0)
        d_w = _flatten_float(np.zeros([nf, net_size]))
    return Encode().flt2bin_ieee([d_avg, d_istd, *d_w])
