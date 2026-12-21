# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model guards for the PT APUMD workflow.

The guard module is torch free, so most of this file runs in the source-tree
environment.  The ``normalized_input`` cases need torch and are skipped unless
the PT runtime is available.
"""

from __future__ import annotations

import json
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

from deepmd.pt.apumd.utils.guard import (
    APUMD_FITTING_ACTIVATION,
    apumd_sub_version,
    check_apumd_block,
    check_user_model,
    config_diff,
    finalize_apumd_model,
    validate_apumd_model,
)
from deepmd.utils.argcheck_apumd import (
    APUMD_MAX_ELEMENT_TYPES,
    validate_apumd_target_type_map,
)


def _standard_model() -> dict:
    """Model as derived by ``ApumdConfig`` for the 128/32/128 v1 preset."""
    return {
        "descriptor": {
            "seed": 1,
            "type": "se_atten",
            "sel": 128,
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "neuron": [32, 32, 32],
            "axis_neuron": 4,
            "attn_layer": 0,
            "type_one_side": True,
            "activation_function": "tanh",
            "tebd_input_mode": "strip",
            "smooth_type_embedding": True,
        },
        "fitting_net": {
            "seed": 1,
            "neuron": [128, 128, 128],
            "activation_function": "tanh4",
            "resnet_dt": False,
        },
    }


def _apumd_input(**apumd_overrides) -> dict:
    apumd = {
        "version": 1,
        "max_nnei": 128,
        "fea_size": 32,
        "net_size": 128,
        "rcut": 6.0,
        "rcut_smth": 0.5,
        "type_map": ["Ge", "Te"],
    }
    apumd.update(apumd_overrides)
    return {
        "apumd": apumd,
        "learning_rate": {
            "type": "exp",
            "start_lr": 1e-3,
            "stop_lr": 3e-8,
            "decay_steps": 5000,
        },
        "training": {
            "numb_steps": 10,
            "disp_file": "lcurve.out",
            "save_ckpt": "model.ckpt",
        },
    }


def test_sub_version_table():
    assert apumd_sub_version(128, 32, 128) == 1
    assert apumd_sub_version(256, 32, 128) == 2
    assert apumd_sub_version(128, 64, 256) == 3
    assert apumd_sub_version(256, 64, 256) == 4
    assert apumd_sub_version(128, 64, 128) == 5
    with pytest.raises(ValueError, match="Unsupported APUMD model size"):
        apumd_sub_version(192, 32, 128)


def test_apumd_target_element_limit_accepts_31():
    validate_apumd_target_type_map(
        [f"E{idx}" for idx in range(APUMD_MAX_ELEMENT_TYPES)]
    )


def test_apumd_target_element_limit_rejects_32():
    with pytest.raises(
        ValueError,
        match=r"at most 31 element types; got 32",
    ):
        validate_apumd_target_type_map([f"E{idx}" for idx in range(32)])


def test_apumd_89_element_source_is_not_a_target():
    source_type_map = [f"E{idx}" for idx in range(89)]
    assert len(source_type_map) == 89
    target_type_map = source_type_map[:31]
    validate_apumd_target_type_map(target_type_map)


def test_apumd_concat_source_migrates_to_two_side_strip():
    import torch

    from deepmd.pt.utils.finetune import (
        migrate_apumd_concat_to_strip,
    )

    target_params = {
        "descriptor": {
            "apumd_enable": True,
            "apumd_two_side_strip": True,
            "tebd_input_mode": "strip",
            "tebd_dim": 8,
        }
    }
    source_params = {"descriptor": {"tebd_input_mode": "concat"}}
    source_matrix = torch.arange(9 * 32, dtype=torch.float64).reshape(9, 32)
    source_state = {
        "model.Default.atomic_model.descriptor.se_atten.filter_layers."
        "networks.0.layers.0.matrix": source_matrix
    }

    radial = migrate_apumd_concat_to_strip(
        "model.Default.atomic_model.descriptor.se_atten.filter_layers."
        "networks.0.layers.0.matrix",
        "model.Default.atomic_model.descriptor.se_atten.filter_layers."
        "networks.0.layers.0.matrix",
        source_state,
        torch.empty(1, 32, dtype=torch.float64),
        target_params,
        source_params,
    )
    strip = migrate_apumd_concat_to_strip(
        "model.Default.atomic_model.descriptor.se_atten.filter_layers_strip."
        "networks.0.layers.0.matrix",
        "model.Default.atomic_model.descriptor.se_atten.filter_layers_strip."
        "networks.0.layers.0.matrix",
        source_state,
        torch.empty(16, 32, dtype=torch.float64),
        target_params,
        source_params,
    )

    torch.testing.assert_close(radial, source_matrix[:1])
    torch.testing.assert_close(strip[:8], source_matrix[1:])
    assert torch.count_nonzero(strip[8:]).item() == 0


def test_finalize_standard_model_is_se_atten_tanh_tanh4():
    model = finalize_apumd_model(_standard_model(), max_nnei=256, type_map=["Ge", "Te"])
    dscp = model["descriptor"]
    assert dscp["type"] == "se_atten"
    assert dscp["activation_function"] == "tanh"
    assert dscp["sel"] == 256
    assert dscp["axis_neuron"] == 4
    assert dscp["attn_layer"] == 0
    assert dscp["type_one_side"] is True
    assert model["fitting_net"]["activation_function"] == APUMD_FITTING_ACTIVATION
    assert model["fitting_net"]["resnet_dt"] is False
    assert model["type_map"] == ["Ge", "Te"]
    # the finished model passes the runtime guard
    validate_apumd_model(model, max_nnei=256)


def test_finalize_converts_tf_descriptor_spelling():
    model = {
        "descriptor": {
            "type": "se_atten",
            "stripped_type_embedding": True,
            "smooth_type_embdding": True,
            "sel": 128,
        },
        "fitting_net": {"neuron": [128, 128, 128]},
    }
    dscp = finalize_apumd_model(model, max_nnei=128)["descriptor"]
    assert "stripped_type_embedding" not in dscp
    assert "smooth_type_embdding" not in dscp
    assert dscp["tebd_input_mode"] == "strip"
    assert dscp["smooth_type_embedding"] is True


def test_check_user_model_rejects_se_atten_v2():
    model = _standard_model()
    model["descriptor"]["type"] = "se_atten_v2"
    with pytest.raises(ValueError, match=r"model\.descriptor\.type"):
        check_user_model(model)


def test_check_user_model_rejects_silu_fitting_activation():
    model = _standard_model()
    model["fitting_net"]["activation_function"] = "silu"
    with pytest.raises(ValueError, match=r"model\.fitting_net\.activation_function"):
        check_user_model(model)

    model = _standard_model()
    model["descriptor"]["activation_function"] = "silu"
    with pytest.raises(ValueError, match=r"model\.descriptor\.activation_function"):
        check_user_model(model)


def test_check_user_model_rejects_two_sided_descriptor():
    model = _standard_model()
    model["descriptor"]["type_one_side"] = False
    with pytest.raises(ValueError, match="type_one_side"):
        check_user_model(model)


def test_check_user_model_accepts_standard_model():
    check_user_model(_standard_model())


def test_validate_apumd_model_rejects_violations():
    model = _standard_model()
    model["descriptor"]["type"] = "se_atten_v2"
    with pytest.raises(ValueError, match=r"descriptor\.type"):
        validate_apumd_model(model)

    model = _standard_model()
    model["descriptor"]["activation_function"] = "silu"
    with pytest.raises(ValueError, match=r"descriptor\.activation_function"):
        validate_apumd_model(model)

    model = _standard_model()
    model["fitting_net"]["activation_function"] = "silu"
    with pytest.raises(ValueError, match=r"fitting_net\.activation_function"):
        validate_apumd_model(model)

    model = _standard_model()
    model["descriptor"]["sel"] = 60
    with pytest.raises(ValueError, match="sel"):
        validate_apumd_model(model, max_nnei=128)

    # the plain PT default is only accepted where fitting.py upgrades it
    model = _standard_model()
    model["fitting_net"]["activation_function"] = "tanh"
    with pytest.raises(ValueError, match=r"fitting_net\.activation_function"):
        validate_apumd_model(model)
    validate_apumd_model(model, allow_fitting_tanh=True)


def test_check_apumd_block_does_not_clamp_unsupported_settings():
    check_apumd_block(_apumd_input()["apumd"])

    with pytest.raises(ValueError, match="Unsupported APUMD model size"):
        check_apumd_block(_apumd_input(net_size=192)["apumd"])
    with pytest.raises(ValueError, match="only version 1"):
        check_apumd_block(_apumd_input(version=0)["apumd"])
    with pytest.raises(ValueError, match=r"apumd\.sel"):
        check_apumd_block(_apumd_input(sel=[60, 60])["apumd"])
    with pytest.raises(ValueError, match="type_one_side"):
        check_apumd_block(_apumd_input(type_one_side=False)["apumd"])


def test_validate_apumd_params_never_mutates_the_input():
    if not _has_torch():
        pytest.skip("PT entrypoint needs torch")
    from deepmd.pt.apumd.entrypoints.train import (
        _validate_apumd_params,
    )

    jdata = _apumd_input(sel=128)
    before = json.dumps(jdata, sort_keys=True)
    _validate_apumd_params(jdata)
    assert json.dumps(jdata, sort_keys=True) == before


def test_config_diff_reports_numpy_and_nested_changes():
    cfg = {"dscp": {"sel": np.int64(128), "neuron": [32, 32, 32]}, "end": ""}
    same = {"dscp": {"sel": 128, "neuron": [32, 32, 32]}, "end": ""}
    assert config_diff(cfg, same) == []

    other = {"dscp": {"sel": 256, "neuron": [32, 32, 32]}, "end": ""}
    diffs = config_diff(cfg, other)
    assert len(diffs) == 1
    assert diffs[0].startswith("dscp.sel")


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _run_normalized_input(tmp_path: Path, jdata: dict) -> dict:
    if not _has_torch():
        pytest.skip("PT entrypoint needs torch")
    from deepmd.pt.apumd.entrypoints.train import (
        normalized_input,
    )

    input_json = tmp_path / "train.json"
    input_json.write_text(json.dumps(jdata), encoding="utf-8")
    return normalized_input(
        str(input_json), str(tmp_path / "apumd"), str(tmp_path / "apumd/config.npy")
    )


@pytest.mark.parametrize(
    "patch, match",
    [
        ({"descriptor": {"type": "se_atten_v2"}}, "model.descriptor.type"),
        ({"fitting_net": {"activation_function": "silu"}}, "activation_function"),
        ({"descriptor": {"type_one_side": False}}, "type_one_side"),
    ],
)
def test_normalized_input_rejects_unsupported_model(
    tmp_path: Path, patch: dict, match: str
):
    jdata = _apumd_input()
    jdata["model"] = patch
    with pytest.raises(ValueError, match=match):
        _run_normalized_input(tmp_path, jdata)


def test_normalized_input_standard_input_uses_se_atten_and_tanh4(tmp_path: Path):
    normalized = _run_normalized_input(tmp_path, _apumd_input())
    model = normalized["model"]
    assert model["descriptor"]["type"] == "se_atten"
    assert model["descriptor"]["activation_function"] == "tanh"
    assert model["fitting_net"]["activation_function"] == "tanh4"
