# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fine-tuning rule helpers for the PyTorch backend."""

from typing import (
    Any,
)

import torch

from deepmd.pt.utils.finetune_state import (
    load_finetune_state,
)
from deepmd.utils.finetune import (
    FinetuneRuleItem,
)
from deepmd.utils.finetune import get_finetune_rule_single as get_finetune_rule_single
from deepmd.utils.finetune import (
    get_finetune_rules_from_model_params,
)
from deepmd.utils.pt_checkpoint import (
    normalize_pt_model_params,
)

__all__ = [
    "get_finetune_rule_single",
    "get_finetune_rules",
    "migrate_apumd_concat_to_strip",
]


def migrate_apumd_concat_to_strip(
    target_key: str,
    source_key: str,
    source_state: dict[str, Any],
    target_value: torch.Tensor,
    target_model_params: dict[str, Any],
    source_model_params: dict[str, Any],
) -> torch.Tensor | None:
    """Migrate a vanilla concat DPA1 weight into an APUMD strip target.

    APUMD uses a radial embedding and a two-side strip type-pair gate.  A
    one-side vanilla DPA1 checkpoint stores the radial channel and neighbor
    type embedding in one concatenated first layer.  The radial row and the
    subsequent layers are directly reusable; one-side type rows initialize
    the neighbor half of the APUMD pair gate and the missing center half starts
    at zero.  A two-side vanilla source already contains both halves.
    """
    target_descriptor = target_model_params.get("descriptor") or {}
    source_descriptor = source_model_params.get("descriptor") or {}
    if not (
        target_descriptor.get("apumd_enable")
        and target_descriptor.get("apumd_two_side_strip")
        and target_descriptor.get("tebd_input_mode") == "strip"
        and source_descriptor.get("tebd_input_mode") == "concat"
    ):
        return None

    tebd_dim = int(target_descriptor.get("tebd_dim", 8))
    if target_key.endswith("type_embedding.embedding.embedding_net.layers.0.bias"):
        if source_key not in source_state:
            return target_value.detach().clone()

    # PT-Expt keeps the dpmodel layer names and stores matrices as "w".
    # Preserve the branch path and the collection index in both layouts.
    if ".embeddings_strip." in target_key or ".embeddings." in target_key:
        radial, gate, matrix = ".embeddings.", ".embeddings_strip.", ".layers.0.w"
    else:
        radial, gate, matrix = (
            ".filter_layers.",
            ".filter_layers_strip.",
            ".layers.0.matrix",
        )

    if gate in target_key:
        concat_key = source_key.replace(gate, radial, 1)
        source_value = source_state.get(concat_key)
        if not torch.is_tensor(source_value):
            return None
        if target_key.endswith(matrix):
            source_rows = int(source_value.shape[0]) - 1
            if source_rows not in (tebd_dim, tebd_dim * 2):
                raise ValueError(
                    "Cannot migrate APUMD strip first layer from concat source "
                    f"{source_key}: expected {tebd_dim + 1} or {tebd_dim * 2 + 1} "
                    f"input rows, got {source_value.shape[0]}."
                )
            migrated = target_value.new_zeros(target_value.shape)
            type_rows = source_value[1:, :].to(migrated)
            migrated[: int(type_rows.shape[0]), :].copy_(type_rows)
            return migrated
        if source_value.shape == target_value.shape:
            return source_value.detach().clone()
        return None

    if radial in target_key and target_key.endswith(matrix):
        source_value = source_state.get(source_key)
        if (
            torch.is_tensor(source_value)
            and source_value.ndim == 2
            and target_value.ndim == 2
            and source_value.shape[0] > target_value.shape[0]
            and source_value.shape[1] == target_value.shape[1]
        ):
            return source_value[: target_value.shape[0], :].detach().clone()

    return None


def _learned_part_path(model: torch.nn.Module) -> str | None:
    """Return the state-dict path of the learned descriptor-fitting part of a model.

    A plain model holds that part as its atomic model and a composition with
    one learned sub-model, such as a bridged one, as that sub-model, so
    fine-tuning between the two transfers the part across the paths. A model
    without a single learned part returns ``None``.
    """
    atomic_model = model.atomic_model
    if getattr(atomic_model, "descriptor", None) is not None:
        return "atomic_model."
    learned = [
        index
        for index, child in enumerate(getattr(atomic_model, "models", ()))
        if getattr(child, "descriptor", None) is not None
    ]
    return f"atomic_model.models.{learned[0]}." if len(learned) == 1 else None


def _move_learned_key(key: str, path: str, source_path: str) -> str:
    """Move a descriptor, fitting-net or long-range key between learned atomic-model paths."""
    for part in ("descriptor.", "fitting_net.", "long_range."):
        if f".{path}{part}" in key:
            return key.replace(f".{path}{part}", f".{source_path}{part}", 1)
    return key


def get_finetune_rules(
    finetune_model: str,
    model_config: dict[str, Any],
    model_branch: str = "",
    change_model_params: bool = True,
) -> tuple[dict[str, Any], dict[str, FinetuneRuleItem]]:
    """Get fine-tuning rules for a single-task or multi-task PyTorch model."""
    state_dict = load_finetune_state(finetune_model)
    if "model" in state_dict:
        state_dict = state_dict["model"]
    return get_finetune_rules_from_model_params(
        normalize_pt_model_params(state_dict["_extra_state"]["model_params"]),
        model_config,
        model_branch=model_branch,
        change_model_params=change_model_params,
        multitask_branch_error=(
            "Multi-task fine-tuning does not support command-line branches chosen!"
            "Please define the 'finetune_head' in each model params!"
        ),
    )
