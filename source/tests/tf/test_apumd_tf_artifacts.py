# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD TensorFlow export offsets and read-only compression."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from deepmd.tf.apumd.entrypoints.freeze import save_weight
from deepmd.tf.apumd.entrypoints.train import derive_apumd_model
from deepmd.tf.apumd.utils.config import ApumdConfig, get_device_config
from deepmd.tf.apumd.utils.fio import FioDic
from deepmd.tf.env import tf
from deepmd.tf.train import trainer


@pytest.mark.parametrize("scope", ["model_attr", "model_attr/model_attr", None])
def test_export_energy_offset(tmp_path: Path, scope: str | None) -> None:
    output = str(tmp_path / "weight.npy")
    fitting = np.array([1.0, -2.0])
    offset = np.array([4.0, -5.5])
    with tf.Graph().as_default(), tf.Session() as sess:
        tf.get_variable("fitting_attr/t_bias_atom_e", initializer=fitting)
        if scope is not None:
            tf.get_variable(f"{scope}/t_out_bias", initializer=offset.reshape(1, 2, 1))
            tf.get_variable(f"{scope}/t_out_std", initializer=np.ones((1, 2, 1)))
        tf.get_variable("final_layer/bias", initializer=np.array([3.0]))
        sess.run(tf.global_variables_initializer())
        save_weight(sess, output)
    data = FioDic().load(output)
    expected = fitting if scope is None else fitting + offset
    # QNN restoration and device wrapping read the flat alias. The final
    # fitting layer's scalar bias is added separately by the wrapper.
    for name in ("t_bias_atom_e", "fitting_attr.t_bias_atom_e"):
        np.testing.assert_array_equal(data[name], expected)
    np.testing.assert_array_equal(data["final_layer.bias"], [3.0])


def test_non_unit_scale_does_not_replace_weights(tmp_path: Path) -> None:
    output = tmp_path / "weight.npy"
    output.write_bytes(b"previous")
    with tf.Graph().as_default(), tf.Session() as sess:
        tf.get_variable("fitting_attr/t_bias_atom_e", initializer=np.ones(2))
        tf.get_variable("model_attr/t_out_std", initializer=np.array([1.0, 0.5]))
        sess.run(tf.global_variables_initializer())
        with pytest.raises(ValueError, match="unit model output scaling"):
            save_weight(sess, str(output))
    assert output.read_bytes() == b"previous"


def _raw() -> dict:
    return {
        "apumd": {
            "version": 1,
            "max_nnei": 128,
            "fea_size": 32,
            "net_size": 128,
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "type_map": ["Ge", "Te"],
        },
        "model": {
            "descriptor": {"sel": 60, "rcut": 9.0, "neuron": [16, 32, 64]},
            "fitting_net": {"neuron": [64, 64]},
        },
        "training": {"training_data": {"systems": ["GeTe"]}, "numb_steps": 4},
    }


@pytest.mark.parametrize("expanded", [False, True])
def test_compression_model_with_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    expanded: bool,
) -> None:
    comp = importlib.import_module("deepmd.tf.entrypoints.compress")
    monkeypatch.chdir(tmp_path)
    script = _raw()
    if expanded:
        derive_apumd_model(script, "train.json", "none", ApumdConfig({}))
        script["apumd"]["quantize_descriptor"] = True
        script["model"]["fitting_net"]["activation_function"] = "tanh"
    FioDic().save("train.json", script)

    def missing(*args: object) -> None:
        raise comp.GraphWithoutTensorError("missing metadata")

    class Derived(Exception):
        pass

    def check(jdata: dict) -> None:
        model = jdata["model"]
        assert model["descriptor"]["sel"] == 128
        assert model["descriptor"]["rcut"] == 6.0
        assert model["fitting_net"]["neuron"] == [128, 128, 128]
        assert jdata["training"] == script["training"]
        assert jdata["apumd"]["quantize_descriptor"] is expanded
        if expanded:
            assert model == script["model"]
        raise Derived

    monkeypatch.setattr(comp, "load_graph_def", lambda _: (object(), None))
    monkeypatch.setattr(comp, "get_tensor_by_name_from_graph", missing)
    monkeypatch.setattr(comp, "update_deepmd_input_for_compression", check)
    with pytest.raises(Derived):
        comp.compress(
            input="input.pb",
            output="output.pb",
            extrapolate=5,
            step=0.01,
            frequency="-1",
            checkpoint_folder=".",
            training_script="train.json",
            mpi_log="master",
            log_path=None,
            log_level=20,
        )


@pytest.mark.parametrize("compress", [True, False])
def test_compression_config_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compress: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "apumd/config.npy"
    target.parent.mkdir()
    target.write_bytes(b"previous")
    script = _raw()
    derive_apumd_model(script, "train.json", "none", ApumdConfig({}))

    class Built(Exception):
        pass

    def build(**kwargs: object) -> None:
        cfg = get_device_config()
        assert cfg.enable
        # The descriptor may save additional data after DPTrainer._init_param.
        cfg.set_ntype(2)
        cfg.save(str(target))
        raise Built

    monkeypatch.setattr(trainer, "Model", build)
    with pytest.raises(Built):
        trainer.DPTrainer(script, run_opt=None, is_compress=compress)
    if compress:
        assert target.read_bytes() == b"previous"
    else:
        assert FioDic().load(str(target))["dscp"]["ntype"] == 2
