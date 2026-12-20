# SPDX-License-Identifier: LGPL-3.0-or-later
"""Test the PT checkpoint attachment and PyTorch fine-tuning path."""

import io
import os
import pickle
import zipfile
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import pytest
import torch

from deepmd.main import (
    main,
    parse_args,
)
from deepmd.pt.apumd.entrypoints.train import (
    _validate_apumd_finetune,
)
from deepmd.pt.utils.finetune import (
    get_finetune_rules,
)
from deepmd.pt.utils.finetune_state import (
    attach_finetune_state,
    load_finetune_state,
)

_BINARY = "network/data/aotinductor/model/model.so"
_ENTRY = "network/finetune_state.pt"


def _inputs(tmp_path: Path) -> tuple[str, str]:
    checkpoint = tmp_path / "weights.pt"
    package = tmp_path / "deployment.pt2"
    torch.save(
        {
            "model": {
                "_extra_state": {"model_params": {"type_map": ["O", "H"]}},
                "weight": torch.tensor([1.0, 2.0], device="cpu"),
            },
            "optimizer": {"step": 12},
        },
        checkpoint,
    )
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr(_BINARY, b"compiled program")
        archive.writestr("model/extra/metadata.json", b"{}")
    return str(checkpoint), str(package)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions")
def test_attach_preserves_permissions(tmp_path: Path) -> None:
    ckpt, package = _inputs(tmp_path)
    Path(package).chmod(0o640)
    attach_finetune_state(ckpt, package)
    assert Path(package).stat().st_mode & 0o777 == 0o640


def test_attach_cli(tmp_path: Path) -> None:
    """A separate output keeps the original archive unchanged."""
    ckpt, package = _inputs(tmp_path)
    out = str(tmp_path / "with_state.pt2")
    original = Path(package).read_bytes()
    main(["--pt", "attach-finetune-state", "-c", ckpt, "-m", package, "-o", out])
    assert Path(package).read_bytes() == original
    args = parse_args(["--pt", "train-apumd", "input.json", "-t", out])
    assert _validate_apumd_finetune(args.finetune) == out
    with zipfile.ZipFile(out) as archive:
        assert archive.read(_BINARY) == b"compiled program"
        assert archive.read("model/extra/metadata.json") == b"{}"
        assert _ENTRY in archive.namelist()
    state = load_finetune_state(out)
    assert "optimizer" not in state
    assert state["model"]["weight"].device.type == "cpu"
    assert state["model"]["weight"].tolist() == [1.0, 2.0]
    with patch(
        "deepmd.pt.utils.finetune.get_finetune_rules_from_model_params"
    ) as get_rules:
        get_finetune_rules(out, {})
        assert get_rules.call_args.args[0] == {"type_map": ["O", "H"]}


def test_deployment_only_and_repeated_attachment(tmp_path: Path) -> None:
    ckpt, package = _inputs(tmp_path)
    with pytest.raises(ValueError, match="attach-finetune-state"):
        _validate_apumd_finetune(package)
    assert attach_finetune_state(ckpt, package) == package
    attached = Path(package).read_bytes()
    with pytest.raises(ValueError, match="already contains"):
        attach_finetune_state(ckpt, package)
    assert Path(package).read_bytes() == attached
    with zipfile.ZipFile(package, "a") as archive:
        archive.writestr("old/finetune_state.pt", b"ambiguous")
    with pytest.raises(ValueError, match="Multiple"):
        load_finetune_state(package)


def test_legacy_embedded_state(tmp_path: Path) -> None:
    ckpt, package = _inputs(tmp_path)
    with zipfile.ZipFile(package, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(_ENTRY, Path(ckpt).read_bytes())
    assert load_finetune_state(package)["model"]["weight"].tolist() == [1.0, 2.0]


def test_reject_invalid_inputs(tmp_path: Path) -> None:
    ckpt, package = _inputs(tmp_path)
    with pytest.raises(ValueError, match="pt2"):
        attach_finetune_state(ckpt, package, str(tmp_path / "out.pb"))
    with pytest.raises(ValueError, match="PyTorch"):
        main(["--tf", "attach-finetune-state", "-c", ckpt, "-m", package])
    invalid = tmp_path / "empty.pt2"
    with zipfile.ZipFile(invalid, "w"):
        pass
    with pytest.raises(ValueError, match="AOTInductor"):
        attach_finetune_state(ckpt, str(invalid))
    original = Path(package).read_bytes()
    torch.save({"model": {"weight": 1}}, ckpt)
    with pytest.raises(ValueError, match="model_params"):
        attach_finetune_state(ckpt, package)
    assert Path(package).read_bytes() == original


def test_failed_write_keeps_package(tmp_path: Path) -> None:
    ckpt, package = _inputs(tmp_path)
    original = Path(package).read_bytes()
    with (
        patch("torch.save", side_effect=OSError("write failed")),
        pytest.raises(OSError, match="write failed"),
    ):
        attach_finetune_state(ckpt, package)
    assert Path(package).read_bytes() == original
    assert set(tmp_path.iterdir()) == {Path(ckpt), Path(package)}


def test_restricted_loading_for_both_sources(tmp_path: Path) -> None:
    """A checkpoint with an unlisted type must never trigger an unsafe retry."""
    ckpt, package = _inputs(tmp_path)
    data = io.BytesIO()
    torch.save(
        {"model": {"_extra_state": {"model_params": {}}, "unexpected": Path(".")}}, data
    )
    Path(ckpt).write_bytes(data.getvalue())
    with zipfile.ZipFile(package, "a") as archive:
        archive.writestr(_ENTRY, data.getvalue())
    for source in (ckpt, package):
        with pytest.raises(pickle.UnpicklingError):
            _validate_apumd_finetune(source)
