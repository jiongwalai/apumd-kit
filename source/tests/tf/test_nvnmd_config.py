# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for NVNMD input isolation and checkpoint forwarding."""

import json
from pathlib import (
    Path,
)

import pytest

from deepmd.tf.nvnmd.data import (
    data,
)
from deepmd.tf.nvnmd.entrypoints import (
    train,
)
from deepmd.tf.nvnmd.utils.config import (
    NvnmdConfig,
)


@pytest.mark.parametrize("version", [0, 1])
def test_neighbor_capacity_templates(version: int) -> None:
    """Selecting a capacity must preserve its count width and training input."""
    small = NvnmdConfig({})
    large = NvnmdConfig({})
    small.init_config_by_version(version, 128)
    large.init_config_by_version(version, 256)
    for cfg, capacity, width in ((small, 128, 8), (large, 256, 9)):
        assert cfg.config["ctrl"]["MAX_NNEI"] == capacity
        assert cfg.config["nbit"]["NBIT_NEIB"] == width
        assert cfg.jdata_deepmd_input["nvnmd"]["max_nnei"] == capacity
    assert data.jdata_deepmd_input_v0["nvnmd"]["max_nnei"] == 128
    assert data.jdata_deepmd_input_v1["nvnmd"]["max_nnei"] == 128


@pytest.mark.parametrize("version", [0, 1])
def test_config_instances_do_not_share_tables(version: int) -> None:
    """Loading and normalizing a model must not mutate another model's defaults."""
    first = NvnmdConfig({})
    second = NvnmdConfig({})
    first.init_config_by_version(version, 128)
    second.init_config_by_version(version, 128)
    first.config["nbit"]["NBIT_NEIB"] = 7
    first.jdata_deepmd_input["nvnmd"]["max_nnei"] = 256
    assert second.config["nbit"]["NBIT_NEIB"] == 8
    assert second.jdata_deepmd_input["nvnmd"]["max_nnei"] == 128


def test_missing_section_disables_previous_nvnmd_model() -> None:
    cfg = NvnmdConfig({})
    cfg.enable = True
    cfg.init_from_jdata({})
    assert not cfg.enable


@pytest.mark.parametrize("option", ["init_model", "restart"])
def test_qnn_checkpoint(
    option: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run both normalizers and inspect the options at the training boundary."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "nvnmd_cfg", NvnmdConfig({}))
    config = {
        "nvnmd": {"sel": [60, 60], "rcut": 6.0, "rcut_smth": 0.5, "max_nnei": 256},
        "training": {"disp_file": "lcurve.out", "save_ckpt": "model.ckpt"},
    }
    input_file = tmp_path / "train.json"
    input_file.write_text(json.dumps(config), encoding="utf-8")
    init_model = "saved.ckpt" if option == "init_model" else None
    restart = "saved.ckpt" if option == "restart" else None

    class TrainingReached(Exception):
        pass

    def check_train(**kwargs: object) -> None:
        assert kwargs["init_model"] == init_model
        assert kwargs["restart"] == restart
        raise TrainingReached

    monkeypatch.setattr(train, "train", check_train)
    defaults = data.jdata_deepmd_input_v0["nvnmd"].copy()
    with pytest.raises(TrainingReached):
        train.train_nvnmd(
            INPUT=str(input_file), step="s2", init_model=init_model, restart=restart
        )
    assert data.jdata_deepmd_input_v0["nvnmd"] == defaults
