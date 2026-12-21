# SPDX-License-Identifier: LGPL-3.0-or-later
"""The published checkpoint and the effective target map take precedence."""

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
from deepmd.pt.apumd.entrypoints.train import (
    _latest_ckpt_file,
    _validate_apumd_params,
    _weight_kind,
    normalized_input,
)
from deepmd.pt_expt.apumd.entrypoints.train import _latest_ckpt
from deepmd.pt_expt.apumd.model import derive_apumd_model


@pytest.mark.parametrize("select", [_latest_ckpt, _latest_ckpt_file])
def test_separate_save_dir(tmp_path, select):
    prefix = tmp_path / "hematite[1].ckpt"
    stale = tmp_path / "hematite[1].ckpt-400.pt"
    stale.touch()
    (tmp_path / "hematite[1].ckpt-ema-900.pt").touch()
    (tmp_path / "hematite[1].ckpt.ema-900.pt").touch()
    assert select(str(prefix)) == str(stale)
    assert _weight_kind(str(stale)) == "live"
    target = tmp_path / "other" / "hematite[1].ckpt-50.pt"
    target.parent.mkdir()
    target.touch()
    Path(f"{prefix}.pt").symlink_to(target.relative_to(tmp_path))
    assert Path(select(str(prefix))).samefile(target)
    target.unlink()
    assert select(str(prefix)) == str(stale)


@pytest.mark.parametrize("use_fallback", [True, False])
def test_only_validate_effective_map(tmp_path, apumd_runtime, use_fallback):
    cfg = json.loads(
        Path(__file__).with_name("ref").joinpath("train_cnn_v1.json").read_text()
    )
    small = ["Ge", "Te"]
    large = [f"T{k}" for k in range(89)]
    cfg["apumd"]["type_map"] = [] if use_fallback else small
    cfg["model"] = {"type_map": small if use_fallback else large}
    _validate_apumd_params(cfg)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(cfg))
    out = tmp_path / "apumd"
    assert (
        normalized_input(str(path), str(out), str(out / "config.npy"))["model"][
            "type_map"
        ]
        == small
    )
    assert derive_apumd_model(cfg, str(path))[4] == small
    cfg["apumd"]["type_map"] = []
    cfg["model"]["type_map"] = large
    with pytest.raises(ValueError, match="at most 31"):
        _validate_apumd_params(cfg)
    with pytest.raises(ValueError, match="at most 31"):
        derive_apumd_model(cfg, str(path))
