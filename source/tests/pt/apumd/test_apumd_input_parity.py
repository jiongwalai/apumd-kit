# SPDX-License-Identifier: LGPL-3.0-or-later
"""Input parity: ``normalized_input`` must follow the TF APUMD rules.

The PT entrypoint needs torch, so this module is skipped outside the PT runtime.
The expectations encode the TF reference
(``deepmd/tf/apumd/entrypoints/train.py:normalized_input`` and
``deepmd/tf/apumd/utils/config.py``).
"""

from __future__ import annotations

import json
from pathlib import (
    Path,
)

import pytest

pytest.importorskip("torch")

from deepmd.pt.apumd.entrypoints.train import (
    _validate_apumd_params,
    normalized_input,
)
from deepmd.utils.compat import update_deepmd_input_for_compression

REF_INPUT = Path(__file__).parent / "ref" / "train_cnn_v1.json"


@pytest.mark.parametrize("with_model", [True, False])
def test_compression_converts_legacy_training_data(with_model: bool) -> None:
    """Compression uses training_data even for model-less APUMD scripts."""
    data = {"systems": ["GeTe"], "batch_size": [2]}
    script = {"apumd": {"type_map": ["Ge", "Te"]}, "training": dict(data)}
    if with_model:
        script["model"] = {"type_map": ["Ge", "Te"]}
    updated = update_deepmd_input_for_compression(script, warning=False)
    assert updated["training"]["training_data"] == data
    assert updated["model"]["type_map"] == ["Ge", "Te"]


def test_compression_rejects_mixed_training_formats() -> None:
    script = {
        "apumd": {"type_map": ["Ge", "Te"]},
        "training": {"systems": ["GeTe"], "training_data": {"systems": ["other"]}},
    }
    with pytest.raises(RuntimeError, match="Both v1"):
        update_deepmd_input_for_compression(script, warning=False)


def test_compression_preserves_nested_training_data() -> None:
    data = {"systems": ["GeTe"], "batch_size": "auto"}
    script = {"apumd": {"type_map": ["Ge", "Te"]}, "training": {"training_data": data}}
    updated = update_deepmd_input_for_compression(script, warning=False)
    assert updated["training"]["training_data"] == data
    assert updated["model"]["type_map"] == ["Ge", "Te"]


def _require_tf_apumd_config() -> None:
    """Skip until B2 (``ApumdConfig`` TF semantics) is merged into the branch."""
    from deepmd.pt.apumd.utils.config import (
        apumd_cfg,
    )

    if not hasattr(apumd_cfg, "fea_size"):
        pytest.skip(
            "ApumdConfig does not implement the TF semantics yet (B2 dependency)"
        )


def _normalize(tmp_path: Path, jdata: dict) -> dict:
    input_json = tmp_path / "train.json"
    input_json.write_text(json.dumps(jdata), encoding="utf-8")
    path_cnn = tmp_path / "apumd"
    return normalized_input(
        str(input_json), str(path_cnn), str(path_cnn / "config.npy")
    )


def _ref_jdata() -> dict:
    return json.loads(REF_INPUT.read_text(encoding="utf-8"))


def test_normalized_model_matches_tf_apumd_rules(tmp_path: Path):
    normalized = _normalize(tmp_path, _ref_jdata())
    model = normalized["model"]
    dscp = model["descriptor"]
    fitn = model["fitting_net"]

    assert dscp["type"] == "se_atten"
    assert dscp["activation_function"] == "tanh"
    assert fitn["activation_function"] == "tanh4"
    assert fitn["resnet_dt"] is False
    assert dscp["sel"] == 128  # sel == max_nnei
    assert dscp["axis_neuron"] == 4
    assert dscp["attn_layer"] == 0
    assert dscp["type_one_side"] is True
    # rcut/rcut_smth come from the apumd block, not from model.descriptor
    assert dscp["rcut"] == pytest.approx(6.0)
    assert dscp["rcut_smth"] == pytest.approx(0.5)
    assert dscp["tebd_input_mode"] == "strip"
    assert model["type_map"] == ["Ge", "Te"]


def test_user_model_block_is_ignored(tmp_path: Path):
    jdata = _ref_jdata()
    user_dscp = jdata["model"]["descriptor"]
    user_fitn = jdata["model"]["fitting_net"]
    assert user_dscp["sel"] == 60
    assert user_dscp["neuron"] == [16, 32, 64]
    assert user_fitn["neuron"] == [64, 64]

    model = _normalize(tmp_path, jdata)["model"]
    dscp = model["descriptor"]
    # nothing structural survives from model.*
    assert dscp["sel"] != user_dscp["sel"]
    assert dscp["rcut"] != user_dscp["rcut"]
    assert dscp["rcut_smth"] != user_dscp["rcut_smth"]
    assert dscp["neuron"] != user_dscp["neuron"]
    assert model["fitting_net"]["neuron"] != user_fitn["neuron"]


def test_normalized_input_paths_and_step_alias(tmp_path: Path):
    normalized = _normalize(tmp_path, _ref_jdata())
    training = normalized["training"]
    path_cnn = tmp_path / "apumd"

    assert training["disp_file"] == str(path_cnn / "lcurve.out")
    assert training["save_ckpt"] == str(path_cnn / "model.ckpt")
    assert "stop_batch" not in training
    assert training["numb_steps"] == 1000000


def test_normalized_apumd_block_is_schema_clean(tmp_path: Path):
    _require_tf_apumd_config()
    normalized = _normalize(tmp_path, _ref_jdata())
    apumd = normalized["apumd"]
    assert apumd["enable"] is True
    assert apumd["version"] == 1
    assert apumd["max_nnei"] == 128
    assert apumd["fea_size"] == 32
    assert apumd["net_size"] == 128
    assert apumd["config_file"].endswith("config.npy")
    # rcut/rcut_smth/type_map/sel are not part of the apumd schema
    for key in ("rcut", "rcut_smth", "type_map", "sel"):
        assert key not in apumd


def test_normalized_input_is_deterministic(tmp_path: Path):
    first = _normalize(tmp_path, _ref_jdata())["model"]
    second = _normalize(tmp_path, _ref_jdata())["model"]
    assert first == second


def test_apumd_rcut_is_required(tmp_path: Path):
    jdata = _ref_jdata()
    del jdata["apumd"]["rcut"]
    # an already-normalized input (the s1 out.json that s2 re-reads) carries
    # rcut in the derived model block; the fallback honours it instead of
    # raising.
    normalized = _normalize(tmp_path, json.loads(json.dumps(jdata)))
    assert normalized["model"]["descriptor"]["rcut"] == pytest.approx(9.0)
    # only when neither block carries rcut is the input rejected
    del jdata["model"]["descriptor"]["rcut"]
    with pytest.raises(ValueError, match=r"apumd\.rcut"):
        _normalize(tmp_path, jdata)


def test_unsupported_network_size_is_rejected(tmp_path: Path):
    jdata = _ref_jdata()
    jdata["apumd"]["net_size"] = 192
    with pytest.raises(ValueError, match="Unsupported APUMD model size"):
        _normalize(tmp_path, jdata)


def test_validate_apumd_params_does_not_clamp():
    jdata = _ref_jdata()
    apumd = dict(jdata["apumd"])
    apumd["max_nnei"] = 192
    jdata["apumd"] = apumd
    before = json.dumps(jdata, sort_keys=True)
    with pytest.raises(ValueError, match="Unsupported APUMD model size"):
        _validate_apumd_params(jdata)
    assert json.dumps(jdata, sort_keys=True) == before


def test_tf_normalization_validates_model_type_map_and_forces_enable(
    tmp_path: Path,
):
    pytest.importorskip("tensorflow")
    from deepmd.tf.apumd.entrypoints.train import (
        normalized_input as tf_normalized_input,
    )

    jdata = _ref_jdata()
    jdata["apumd"].pop("type_map")
    jdata["apumd"]["enable"] = False
    jdata["model"]["type_map"] = [f"E{idx}" for idx in range(32)]
    input_json = tmp_path / "tf_train.json"
    input_json.write_text(json.dumps(jdata), encoding="utf-8")

    with pytest.raises(ValueError, match="at most 31 element types; got 32"):
        tf_normalized_input(
            str(input_json),
            str(tmp_path / "apumd"),
            str(tmp_path / "apumd" / "config.npy"),
        )

    jdata["model"]["type_map"] = ["Ge", "Te"]
    input_json.write_text(json.dumps(jdata), encoding="utf-8")
    normalized = tf_normalized_input(
        str(input_json),
        str(tmp_path / "apumd"),
        str(tmp_path / "apumd" / "config.npy"),
    )
    assert normalized["model"]["type_map"] == ["Ge", "Te"]
    assert normalized["apumd"]["enable"] is True
