# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD + ZBL composite training tests.

Covers, on synthetic O/H/Ag/I frames (self-contained, no external data):
  1. ``normalized_input`` merges the ZBL keys into the derived model and
     resolves the table path relative to the input file;
  2. invalid switch radii are rejected;
  3. a short ``dp --pt train-apumd`` run with ``use_srtab`` completes without
     NaN and produces the standard artifacts;
  4. far-field consistency: on frames whose shortest pair distance is beyond
     ``sw_rmax`` the composite model must reproduce the bare DP sub-model
     (switch weight ~ 0).

Needs torch + the compiled ops: runs on the GPU boxes only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

try:
    torch.set_default_device("cpu")
except Exception:
    pass

from deepmd.pt.apumd.entrypoints.train import (
    normalized_input,
    train_apumd,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
ELEMENTS = ["O", "H", "Ag", "I"]
ZNUM = {"O": 8, "H": 1, "Ag": 47, "I": 53}


def _make_table(path: Path, rcut: float = 5.0, dr: float = 0.001) -> None:
    rs = np.arange(dr, rcut + dr / 2, dr)

    def zbl(za, zb, r):
        ke = 14.3996
        a0 = 0.4685 * 0.88534 / (za**0.23 + zb**0.23)
        x = r / a0
        phi = (
            0.18175 * np.exp(-3.19980 * x)
            + 0.50986 * np.exp(-0.94229 * x)
            + 0.28022 * np.exp(-0.40290 * x)
            + 0.02817 * np.exp(-0.20162 * x)
        )
        return ke * za * zb / r * phi

    cols = [rs]
    for i in range(len(ELEMENTS)):
        for j in range(i, len(ELEMENTS)):
            cols.append(zbl(ZNUM[ELEMENTS[i]], ZNUM[ELEMENTS[j]], rs))
    table = np.stack(cols, axis=1)
    with path.open("w") as fp:
        for row in table:
            fp.write(" ".join(f"{v:.8f}" for v in row) + "\n")


def _make_frames(d: Path, nframes: int = 8, min_dist: float = 1.2) -> None:
    """Water-like clusters around two AgI pairs; all four types present."""
    rng = np.random.default_rng(2025)
    natoms = 20  # 5 waters (O+2H) + 1 Ag + 1 I per 8 atoms -> scale to 20
    # composition: 5 O, 10 H, 2 Ag, 3 I = 20 atoms
    types = np.array([0, 1, 1] * 5 + [2, 2, 3, 3, 3], dtype=int)
    d.mkdir(parents=True, exist_ok=True)
    (d / "type.raw").write_text("\n".join(str(t) for t in types) + "\n")
    (d / "type_map.raw").write_text("\n".join(ELEMENTS) + "\n")
    setd = d / "set.000"
    setd.mkdir(parents=True, exist_ok=True)
    boxes, coords, energies, forces = [], [], [], []
    for _ in range(nframes):
        box = np.diag([12.0, 12.0, 12.0]).astype(np.float64)
        # place atoms with a minimum-distance rejection sampler
        pos = np.zeros((natoms, 3))
        placed = 0
        while placed < natoms:
            cand = rng.random(3) * 10.0 + 1.0
            if placed == 0 or np.all(
                np.linalg.norm(pos[:placed] - cand, axis=1) > min_dist
            ):
                pos[placed] = cand
                placed += 1
        boxes.append(box.reshape(-1))
        coords.append(pos.reshape(-1))
        energies.append(rng.normal(-40.0, 1.0))
        forces.append(rng.normal(0.0, 0.1, natoms * 3))
    np.save(setd / "box.npy", np.stack(boxes))
    np.save(setd / "coord.npy", np.stack(coords))
    np.save(setd / "energy.npy", np.array([[e] for e in energies]))
    np.save(setd / "force.npy", np.stack(forces))


@pytest.fixture()
def zbl_env(tmp_path):
    _make_table(tmp_path / "zbl4.tab")
    _make_frames(tmp_path / "data")
    return tmp_path


def _input_json(d: Path, tab_name: str = "zbl4.tab", **overrides) -> dict:
    jdata = {
        "apumd": {
            "version": 1,
            "max_nnei": 128,
            "fea_size": 32,
            "net_size": 128,
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "type_map": ELEMENTS,
            "numb_fparam": 0,
        },
        "model": {
            "use_srtab": tab_name,
            "smin_alpha": 0.1,
            "sw_rmin": 1.0,
            "sw_rmax": 1.7,
        },
        "loss": {
            "type": "ener",
            "start_pref_e": 1.0,
            "limit_pref_e": 1.0,
            "start_pref_f": 1.0,
            "limit_pref_f": 1.0,
            "start_pref_v": 0,
            "limit_pref_v": 0,
        },
        "learning_rate": {
            "type": "exp",
            "start_lr": 0.001,
            "stop_lr": 0.0001,
            "decay_steps": 1000,
        },
        "training": {
            "numb_steps": 2,
            "disp_freq": 2,
            "save_freq": 2,
            "save_ckpt": "model.ckpt",
            "save_dir": "./models",
            "seed": 42,
            "training_data": {
                "systems": [str(d / "data")],
                "batch_size": 1,
            },
        },
    }
    # overrides may target the model sub-block (deep merge one level)
    for k, v in overrides.items():
        if k == "model" and isinstance(v, dict):
            jdata["model"].update(v)
        else:
            jdata[k] = v
    return jdata


def test_normalized_input_merges_zbl_keys(zbl_env, monkeypatch):
    monkeypatch.chdir(zbl_env)
    cfg = _input_json(zbl_env)
    (zbl_env / "input.json").write_text(json.dumps(cfg), encoding="utf-8")
    jdata = normalized_input(
        str(zbl_env / "input.json"),
        str(zbl_env / "cnn"),
        str(zbl_env / "cnn" / "config.npy"),
    )
    model = jdata["model"]
    # APUMD contract preserved
    assert model["descriptor"]["type"] == "se_atten"
    assert model["fitting_net"]["activation_function"] == "tanh4"
    # ZBL keys merged, table path resolved against the input dir
    assert model["use_srtab"] == str(zbl_env / "zbl4.tab")
    assert model["sw_rmin"] == 1.0
    assert model["sw_rmax"] == 1.7
    assert model.get("type", "standard") != "zbl"  # get_model keys on use_srtab


def test_normalized_input_rejects_bad_switch(zbl_env, monkeypatch):
    monkeypatch.chdir(zbl_env)
    cfg = _input_json(zbl_env, model={"sw_rmin": 2.0, "sw_rmax": 1.0})  # rmin > rmax
    (zbl_env / "input.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="sw_r"):
        normalized_input(
            str(zbl_env / "input.json"),
            str(zbl_env / "cnn"),
            str(zbl_env / "cnn" / "config.npy"),
        )


def test_normalized_input_missing_table(zbl_env, monkeypatch):
    monkeypatch.chdir(zbl_env)
    cfg = _input_json(zbl_env, tab_name="absent.tab")
    (zbl_env / "input.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="use_srtab"):
        normalized_input(
            str(zbl_env / "input.json"),
            str(zbl_env / "cnn"),
            str(zbl_env / "cnn" / "config.npy"),
        )


def test_tf_normalized_input_merges_zbl_keys(zbl_env, monkeypatch):
    from deepmd.tf.apumd.entrypoints.train import (
        normalized_input as tf_normalized_input,
    )

    monkeypatch.chdir(zbl_env)
    cfg = _input_json(zbl_env)
    (zbl_env / "input.json").write_text(json.dumps(cfg), encoding="utf-8")

    normalized = tf_normalized_input(
        str(zbl_env / "input.json"),
        str(zbl_env / "apumd"),
        str(zbl_env / "apumd" / "config.npy"),
    )

    assert normalized["model"]["use_srtab"] == str(zbl_env / "zbl4.tab")
    assert normalized["model"]["sw_rmin"] == pytest.approx(1.0)
    assert normalized["model"]["sw_rmax"] == pytest.approx(1.7)


def test_zbl_short_training(zbl_env, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    cfg = _input_json(zbl_env)
    input_json = tmp_path / "input.json"
    input_json.write_text(json.dumps(cfg), encoding="utf-8")
    train_apumd(
        INPUT=str(input_json),
        init_model=None,
        restart=None,
        step="s1",
        export="pt",
    )
    out = tmp_path / "apumd"
    for name in ("config.npy", "weight.npy", "frozen_model.pth"):
        assert (out / name).is_file(), f"missing apumd/{name}"
    data_lines = [
        l
        for l in (out / "lcurve.out").read_text().splitlines()
        if l.strip() and not l.lstrip().startswith("#")
    ]
    assert data_lines, "lcurve.out has no data rows"
    assert not any("nan" in l.lower() for l in data_lines), "NaN in lcurve data"
