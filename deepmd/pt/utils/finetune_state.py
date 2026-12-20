# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read and attach PyTorch fine-tuning weights without loading compiled code."""

import os
import shutil
import tempfile
import zipfile
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import torch

_ENTRY = "finetune_state.pt"


def _state_entries(package: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    """Find both legacy and current state entries without extracting files."""
    return [
        member
        for member in package.infolist()
        if member.filename.rsplit("/", 1)[-1] == _ENTRY
    ]


def load_finetune_state(path: str) -> dict[str, Any]:
    """Load a PT checkpoint or the training state embedded in a PT2 archive.

    Map tensors to CPU before remapping element types. The caller transfers
    weights to the selected device when loading the target model.
    """
    if Path(path).suffix.lower() == ".pt2":
        with zipfile.ZipFile(path) as package:
            entries = _state_entries(package)
            if not entries:
                raise ValueError(
                    f"{path} has no embedded PyTorch checkpoint. Use the source "
                    ".pt file or run `dp --pt attach-finetune-state` first."
                )
            if len(entries) != 1:
                raise ValueError(f"Multiple fine-tuning states found in {path}.")
            with package.open(entries[0]) as stream:
                state = torch.load(stream, map_location="cpu", weights_only=True)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)

    model = state.get("model", state) if isinstance(state, dict) else None
    extra = model.get("_extra_state") if isinstance(model, dict) else None
    if not isinstance(extra, dict) or not isinstance(extra.get("model_params"), dict):
        raise ValueError(f"{path} is missing _extra_state.model_params.")
    return state


def attach_finetune_state(ckpt: str, model: str, output: str | None = None) -> str:
    """Attach model weights to an AOTInductor archive for PyTorch fine-tuning.

    Use a checkpoint from the same model. No training weights can be
    reconstructed from the compiled program. Only the model state is copied,
    excluding optimizer and other training run state. By default the original
    package is replaced atomically after the copy succeeds.
    """
    destination = Path(output if output is not None else model)
    if Path(ckpt).suffix.lower() != ".pt":
        raise ValueError("--ckpt expects a .pt training checkpoint.")
    if Path(model).suffix.lower() != ".pt2" or destination.suffix.lower() != ".pt2":
        raise ValueError("--model and --output must be .pt2 paths.")
    state = load_finetune_state(ckpt)
    temporary = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
    try:
        with temporary, open(model, "rb") as source:
            # Appending preserves the original offsets of aligned AOTI records.
            shutil.copyfileobj(source, temporary)
            with zipfile.ZipFile(temporary, "a") as package:
                if _state_entries(package):
                    raise ValueError(f"{model} already contains a fine-tuning state.")
                roots = {
                    name.partition("data/aotinductor/")[0]
                    for name in package.namelist()
                    if name.startswith("data/aotinductor/")
                    or "/data/aotinductor/" in name
                }
                if len(roots) != 1:
                    raise ValueError(f"Expected one AOTInductor package in {model}.")
                with package.open(roots.pop() + _ENTRY, "w", force_zip64=True) as entry:
                    torch.save({"model": state.get("model", state)}, entry)
        # Keep an existing destination's access policy on atomic replacement.
        shutil.copymode(destination if destination.exists() else model, temporary.name)
        os.replace(temporary.name, destination)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return str(destination)
