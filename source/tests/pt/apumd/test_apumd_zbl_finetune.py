# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transfer a DPA1 concat descriptor into a ZBL-wrapped APUMD model."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.pt.apumd.entrypoints.train import (
    normalized_input,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt.utils.finetune import (
    get_finetune_rules,
)
from deepmd.utils.argcheck import (
    normalize,
)
from deepmd.utils.compat import (
    update_deepmd_input,
)

BASE_INPUT = Path(__file__).resolve().parent / "ref" / "train_cnn_v1.json"
DATA = Path(__file__).resolve().parents[4] / "examples" / "nvnmd" / "data"


@pytest.mark.parametrize("source_zbl", [False, True])
def test_zbl_concat_to_strip(tmp_path, monkeypatch, source_zbl: bool) -> None:
    """Split the source radial and type rows whether or not it also uses ZBL."""
    monkeypatch.chdir(tmp_path)
    config = normalized_input(str(BASE_INPUT), ".", "config.npy")
    apumd_cfg.save("config.npy")
    config["training"]["training_data"]["systems"] = [str(DATA)]
    config = normalize(update_deepmd_input(config, warning=False))
    radius = np.linspace(0.0, 6.0, 61)
    pair = np.exp(-radius)
    np.savetxt("pair.txt", np.column_stack((radius, pair, pair, pair)))
    zbl = {"use_srtab": "pair.txt", "sw_rmin": 0.8, "sw_rmax": 1.0}
    source = deepcopy(config)
    source.pop("apumd")
    source["model"]["descriptor"].update(
        tebd_input_mode="concat", apumd_enable=False, apumd_two_side_strip=False
    )
    if source_zbl:
        source["model"].update(zbl)
    original = get_trainer(source)
    atomic = original.model.atomic_model
    descriptor = (atomic.models[0] if source_zbl else atomic).descriptor
    concat = descriptor.se_atten.filter_layers.networks[0].layers[0].matrix
    torch.save({"model": original.wrapper.state_dict()}, "concat.pt")

    config["model"].update(zbl)
    _, links = get_finetune_rules(
        "concat.pt", config["model"], change_model_params=False
    )
    trainer = get_trainer(config, finetune_model="concat.pt", finetune_links=links)
    block = trainer.model.atomic_model.models[0].descriptor.se_atten
    radial = block.filter_layers.networks[0].layers[0].matrix
    strip = block.filter_layers_strip.networks[0].layers[0].matrix
    torch.testing.assert_close(radial, concat[:1])
    torch.testing.assert_close(strip[: len(concat) - 1], concat[1:])
    assert torch.count_nonzero(strip[len(concat) - 1 :]) == 0
