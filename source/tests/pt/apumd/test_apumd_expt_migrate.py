# SPDX-License-Identifier: LGPL-3.0-or-later
"""Initialize PT-Expt APUMD gates from ordinary DPA1 checkpoints."""

import json
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.pt_expt.apumd.entrypoints.train import (
    _normalized_input,
)
from deepmd.pt_expt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt_expt.model import (
    get_model,
)
from deepmd.pt_expt.train.wrapper import (
    ModelWrapper,
)
from deepmd.pt_expt.utils.finetune import (
    get_finetune_rules,
)
from deepmd.utils.argcheck import (
    normalize,
)
from deepmd.utils.compat import (
    update_deepmd_input,
)


@pytest.mark.parametrize("one_side", [True, False])
def test_expt_concat_to_strip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_side: bool
) -> None:
    """Check row order, zero-filled center channels and later layers in the trainer."""
    monkeypatch.chdir(tmp_path)
    Path("apumd").mkdir()
    ref = Path(__file__).resolve().parent / "ref" / "train_cnn_v1.json"
    data = Path(__file__).resolve().parents[4] / "examples" / "nvnmd" / "data"
    config = _normalized_input(
        json.loads(ref.read_text()), str(ref), qnn=False, qnn_numb_steps=0
    )
    config["training"]["training_data"]["systems"] = [str(data)]
    config = normalize(update_deepmd_input(config, warning=False))
    source = deepcopy(config["model"])
    source["descriptor"].update(
        tebd_input_mode="concat",
        type_one_side=one_side,
        apumd_enable=False,
        apumd_two_side_strip=False,
    )
    original = get_model(deepcopy(source))
    layers = original.atomic_model.descriptor.se_atten.embeddings[0].layers
    # Distinguish copying later matrices from coincidentally reusing the seed.
    with torch.no_grad():
        layers[1].w.fill_(0.125)
    wrapper = ModelWrapper(original, model_params=source)
    torch.save({"model": wrapper.state_dict()}, "concat.pt")
    _, links = get_finetune_rules(
        "concat.pt", config["model"], change_model_params=False
    )
    trainer = get_trainer(config, finetune_model="concat.pt", finetune_links=links)
    block = trainer.model.atomic_model.descriptor.se_atten
    radial = block.embeddings[0].layers
    gate = block.embeddings_strip[0].layers
    concat = layers[0].w
    width = len(concat) - 1
    assert len(gate[0].w) == width * (2 if one_side else 1)
    torch.testing.assert_close(radial[0].w.cpu(), concat[:1].cpu())
    torch.testing.assert_close(gate[0].w[:width].cpu(), concat[1:].cpu())
    assert torch.count_nonzero(gate[0].w[width:]) == 0
    for target in (radial, gate):
        torch.testing.assert_close(target[1].w.cpu(), layers[1].w.cpu())
