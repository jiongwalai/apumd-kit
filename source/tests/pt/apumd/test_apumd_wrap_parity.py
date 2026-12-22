# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device package layout parity with the frozen TF packer.

The fixtures include the APUMD v1.1.2.0 CNN ``config``/``weight`` and the
frozen TF ``map`` of the GeTe example (``ref/`` next to this file).
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from deepmd.pt.apumd.entrypoints.train import (
    _should_run_s2,
    train_apumd,
)
from deepmd.pt.apumd.entrypoints.wrap import (
    Wrap,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.encode import (
    Encode,
)
from deepmd.pt.apumd.utils.pack import (
    wrap_dat,
    wrap_dat_extend,
    wrap_fparam,
)

REF_DIR = Path(__file__).parent / "ref"
CONFIG = REF_DIR / "config_v1_cnn.npy"
WEIGHT = REF_DIR / "weight_v1_cnn.npy"
MAP = REF_DIR / "map_v1_cnn.npy"

#: size.NH_DATA / size.NW_DATA written by the reference (TF) export
GOLDEN_NH = [128, 12544, 12544, 6144, 6144, 128, 65536, 65536, 32768, 4096]
GOLDEN_NW = [18, 18, 18, 8, 8, 8, 8, 8, 8, 8]
#: one header row of 128 x 32 bit
HEADER_BYTES = 512


def _load(path):
    return dict(np.load(path, allow_pickle=True)[0])


def _write_cases(tmp_path, numb_fparam=0):
    cfg = _load(CONFIG)
    cfg["dscp"] = dict(cfg["dscp"])
    cfg["fitn"] = dict(cfg["fitn"])
    cfg["size"] = dict(cfg["size"])
    cfg["fitn"]["numb_fparam"] = numb_fparam
    cfg["dscp"]["dmin"] = 0.5
    cfg_path = tmp_path / "config.npy"
    np.save(cfg_path, [cfg])

    weight = _load(WEIGHT)
    if numb_fparam:
        net_size = int(cfg["fitn"]["neuron"][0])
        weight["fitting_attr.t_fparam_avg"] = np.zeros(numb_fparam)
        weight["fitting_attr.t_fparam_istd"] = np.ones(numb_fparam)
        weight["layer_0.fweight"] = np.linspace(
            -0.5, 0.5, numb_fparam * net_size
        ).reshape(numb_fparam, net_size)
    weight_path = tmp_path / "weight.npy"
    np.save(weight_path, [weight])
    return cfg_path, weight_path


def _segment_bytes(nh, nw):
    """Bytes of one padded segment: rows rounded up to full 32-bit words."""
    w_full = int(np.ceil(nw * 4 / 32) * 32)
    return nh * w_full // 8


def _abs_model(tmp_path, numb_fparam=0):
    cfg_path, weight_path = _write_cases(tmp_path, numb_fparam)
    model = tmp_path / "model.pb"
    Wrap(str(cfg_path), str(weight_path), str(MAP), str(model)).wrap()
    return cfg_path, model


def test_fparam_zero_segment_is_written():
    """numb_fparam == 0 still emits d_avg/d_istd = 0 and a [0, net_size] weight."""
    seg = wrap_fparam(0, 128, {})
    assert len(seg) == 2
    assert seg == [Encode().flt2bin_one_ieee(0.0)] * 2

    hfpa = Encode().bin2hex(seg)
    h, w, padded = wrap_dat(hfpa, "fparam")
    assert (h, w) == (2, 8)
    assert padded == hfpa

    ext = wrap_dat_extend(hfpa, "fparam", apumd_cfg.nbit)
    assert len(ext) == 3 + h  # [segment id, height, width] + data rows
    header = [int(row, 16) for row in ext[:3]]
    assert header == [1, 2, 8]  # SEG_ID["fparam"], height, width(hex chars)
    assert ext[3:] == hfpa


def test_fparam_nonzero_segment_order():
    """``d_avg``, ``d_istd`` then the flattened first-layer fparam weights.

    The device applies one shared normalization to both parameter rows.
    """
    weight = {
        "fitting_attr.t_fparam_avg": np.array([0.25, 0.25]),
        "fitting_attr.t_fparam_istd": np.array([2.0, 2.0]),
        "layer_0.fweight": np.arange(6, dtype=np.float64).reshape(2, 3),
    }
    seg = wrap_fparam(2, 3, weight)
    e = Encode()
    assert len(seg) == 2 + 6
    assert seg[0] == e.flt2bin_one_ieee(0.25)
    assert seg[1] == e.flt2bin_one_ieee(2.0)
    assert seg[2] == e.flt2bin_one_ieee(0.0)
    assert seg[-1] == e.flt2bin_one_ieee(5.0)


@pytest.mark.parametrize(
    "key", ["fitting_attr.t_fparam_avg", "fitting_attr.t_fparam_istd"]
)
def test_fparam_rejects_independent_statistics(key):
    weight = {
        "fitting_attr.t_fparam_avg": np.zeros(2),
        "fitting_attr.t_fparam_istd": np.ones(2),
        "layer_0.fweight": np.arange(6).reshape(2, 3),
    }
    weight[key][1] += 0.5
    with pytest.raises(ValueError, match=re.escape(key)):
        wrap_fparam(2, 3, weight)


def test_fparam_rejects_truncated_weight_rows():
    weight = {
        "fitting_attr.t_fparam_avg": np.zeros(2),
        "fitting_attr.t_fparam_istd": np.ones(2),
        "layer_0.fweight": np.ones((1, 3)),
    }
    with pytest.raises(ValueError, match=r"layer_0\.fweight"):
        wrap_fparam(2, 3, weight)


def test_pack_rewrites_tf_golden_size_tables(tmp_path):
    """The ten regular segments keep the NH/NW of the TF reference export."""
    cfg_path, model = _abs_model(tmp_path, 0)
    cfg_out = _load(cfg_path)
    assert cfg_out["size"]["NH_DATA"] == GOLDEN_NH
    assert cfg_out["size"]["NW_DATA"] == GOLDEN_NW

    expected = HEADER_BYTES + sum(
        _segment_bytes(nh, nw) for nh, nw in zip(GOLDEN_NH, GOLDEN_NW, strict=False)
    )
    # fparam extension: 3 header words + (2 statistics + 0 weights) rows
    expected += (3 + 2) * 4
    assert model.stat().st_size == expected


def test_header_layout(tmp_path):
    """Header words: version word, nhead, NH/NW, rcut, ntype and SEL."""
    cfg_path = _abs_model(tmp_path, 0)[0]
    cfg_out = _load(cfg_path)
    wrap = Wrap.__new__(Wrap)  # only wrap_head is needed
    head = wrap.wrap_head(cfg_out["size"]["NH_DATA"], cfg_out["size"]["NW_DATA"])
    assert len(head) == 1
    raw = head[0]
    assert len(raw) == 1024  # 128 x 32 bit in hex

    words = [int(raw[i : i + 8], 16) for i in range(0, len(raw), 8)]
    version = int(cfg_out["ctrl"]["VERSION"])
    sub_version = int(cfg_out["ctrl"]["SUB_VERSION"])
    patch_version = int(cfg_out["ctrl"].get("PATCH_VERSION", 0))
    # the version word is the last word of the (left padded) header row
    assert words[-1] == version + (sub_version << 8) + (patch_version << 16)
    assert words[-2] == 128  # nhead
    assert words[-12:-2] == list(reversed(GOLDEN_NH))
    assert words[-22:-12] == list(reversed(GOLDEN_NW))
    assert words[-23] == round(float(cfg_out["dscp"]["rcut"]) * 2**23)
    assert words[-24] == int(cfg_out["dscp"]["ntype"])
    assert words[-25] == int(cfg_out["dscp"]["SEL"])


@pytest.mark.parametrize("numb_fparam", [1, 2, 4])
def test_fparam_does_not_touch_size_tables(tmp_path, numb_fparam):
    """The extension segment stays outside size.NH_DATA / size.NW_DATA."""
    cfg_path, model = _abs_model(tmp_path, numb_fparam)
    cfg_out = _load(cfg_path)
    assert cfg_out["size"]["NH_DATA"] == GOLDEN_NH
    assert cfg_out["size"]["NW_DATA"] == GOLDEN_NW

    net_size = int(cfg_out["fitn"]["neuron"][0])
    rows = 2 + numb_fparam * net_size
    expected = (
        HEADER_BYTES
        + sum(
            _segment_bytes(nh, nw) for nh, nw in zip(GOLDEN_NH, GOLDEN_NW, strict=False)
        )
        + (3 + rows) * 4
    )
    assert model.stat().st_size == expected


def test_mapt_rejects_non_tanh_activation(tmp_path):
    """The device packer hard codes tanh, so any other activation must fail."""
    from deepmd.pt.apumd.entrypoints.mapt import (
        MapTable,
    )

    cfg = _load(CONFIG)
    cfg["dscp"] = dict(cfg["dscp"])
    cfg_path = tmp_path / "config_act.npy"

    cfg["dscp"]["activation_function"] = "silu"
    np.save(cfg_path, [cfg])
    with pytest.raises(ValueError, match="tanh"):
        MapTable(str(cfg_path), str(WEIGHT), str(MAP))

    cfg["dscp"]["activation_function"] = "tanh"
    np.save(cfg_path, [cfg])
    assert MapTable(str(cfg_path), str(WEIGHT), str(MAP)) is not None


def test_wrap_is_idempotent(tmp_path):
    """Re-packing the config written by wrap must reproduce the same bytes."""
    cfg_path, model = _abs_model(tmp_path, 0)
    first = model.read_bytes()
    Wrap(str(cfg_path), str(tmp_path / "weight.npy"), str(MAP), str(model)).wrap()
    assert model.read_bytes() == first


def test_s2_is_skipped_for_zero_qnn_steps(monkeypatch, tmp_path):
    """A zero step QNN must not write config_qnn.npy (B5 stage list)."""
    assert _should_run_s2("all", 0) is False
    assert _should_run_s2("s2", 0) is False
    assert _should_run_s2("s1", 100) is False
    assert _should_run_s2("s2", 5) is True
    assert _should_run_s2("all", 5) is True

    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.json").write_text(
        json.dumps({"apumd": {"qnn_numb_steps": 0}, "training": {}}),
        encoding="utf-8",
    )
    train_apumd(INPUT="input.json", init_model=None, restart=None, step="s2")
    assert not (tmp_path / "apumd_out" / "config_qnn.npy").exists()
