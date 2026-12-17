# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ordinary TensorFlow models must be independent of APUMD export state."""

import numpy as np
import pytest

from deepmd.tf.apumd.utils.config import (
    ApumdConfig,
    apumd_cfg,
    get_device_config,
    get_model_config,
)
from deepmd.tf.apumd.utils.network import (
    one_layer,
)
from deepmd.tf.descriptor import (
    DescrptSeA,
)
from deepmd.tf.env import (
    GLOBAL_TF_FLOAT_PRECISION,
    tf,
)
from deepmd.tf.fit import (
    EnerFitting,
)
from deepmd.tf.model import (
    EnerModel,
)
from deepmd.tf.nvnmd.utils.config import (
    nvnmd_cfg,
)
from deepmd.tf.train import (
    trainer,
)


@pytest.mark.parametrize("settings", [{}, {"apumd": {"enable": False}}])
def test_ordinary_trainer_accepts_per_type_selection(
    monkeypatch: pytest.MonkeyPatch,
    settings: dict,
) -> None:
    """A previous device export must not impose a scalar neighbor limit."""
    monkeypatch.setattr(nvnmd_cfg, "enable", False)
    monkeypatch.setattr(apumd_cfg, "enable", True)
    monkeypatch.setattr(apumd_cfg, "max_nnei", 128)
    model = {
        "type_map": ["O", "H"],
        "descriptor": {"type": "se_e2_a", "sel": [90, 90]},
        "fitting_net": {},
    }

    class ModelReached(Exception):
        pass

    def check_model(**kwargs: dict) -> None:
        assert kwargs["descriptor"]["sel"] == [90, 90]
        assert not get_model_config().enable
        raise ModelReached

    monkeypatch.setattr(trainer, "Model", check_model)
    with pytest.raises(ModelReached):
        trainer.DPTrainer({"model": model, **settings}, run_opt=None)
    assert not get_model_config().enable
    assert apumd_cfg.enable


def test_nested_build_restores_active_trainer() -> None:
    """Failed model construction must unwind to the previous trainer."""
    enabled = ApumdConfig({})
    enabled.enable = True
    ordinary = ApumdConfig({})
    with enabled.model_build():
        assert get_model_config() is enabled
        assert get_device_config() is enabled
        with (
            pytest.raises(RuntimeError, match="incomplete graph"),
            ordinary.model_build(),
        ):
            assert get_model_config() is ordinary
            raise RuntimeError("incomplete graph")
        assert get_model_config() is enabled
    assert not get_model_config().enable


def test_explicit_device_layer_uses_standalone_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """APUMD exposes the layer builder for use outside a trainer."""
    monkeypatch.setattr(apumd_cfg, "enable", True)
    monkeypatch.setattr(apumd_cfg, "restore_fitting_net", False)
    monkeypatch.setattr(apumd_cfg, "quantize_fitting_net", False)
    assert get_device_config() is apumd_cfg
    assert not get_model_config().enable
    with tf.Graph().as_default():
        layer = one_layer(tf.ones([2, 4], GLOBAL_TF_FLOAT_PRECISION), 3, seed=11)
        assert layer.shape.as_list() == [2, 3]


def _predict() -> list[np.ndarray]:
    with tf.Graph().as_default():
        tf.set_random_seed(42)
        descriptor = DescrptSeA(
            rcut=6.0,
            rcut_smth=0.5,
            sel=[2, 2],
            neuron=[4, 8],
            axis_neuron=2,
            seed=12,
            uniform_seed=True,
        )
        fitting = EnerFitting(
            ntypes=descriptor.get_ntypes(),
            dim_descrpt=descriptor.get_dim_out(),
            neuron=[8, 8],
            seed=3,
            uniform_seed=True,
        )
        model = EnerModel(descriptor, fitting, type_map=["O", "H"])
        prediction = model.build(
            tf.constant([0.0, 0.0, 0.0, 1.1, 0.0, 0.0], GLOBAL_TF_FLOAT_PRECISION),
            tf.constant([0, 1], tf.int32),
            tf.constant([2, 2, 1, 1], tf.int32),
            tf.constant(np.eye(3).reshape(1, 9) * 20, GLOBAL_TF_FLOAT_PRECISION),
            tf.constant([], tf.int32),
            {},
        )
        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            return sess.run([prediction[key] for key in ("energy", "force", "virial")])


def test_predictions_ignore_exported_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """A device bias and table must not change an unrelated se_e2_a graph."""
    monkeypatch.setattr(nvnmd_cfg, "enable", False)
    monkeypatch.setattr(apumd_cfg, "enable", False)
    reference = _predict()
    monkeypatch.setattr(apumd_cfg, "enable", True)
    monkeypatch.setattr(apumd_cfg, "restore_descriptor", True)
    monkeypatch.setattr(apumd_cfg, "quantize_descriptor", True)
    monkeypatch.setattr(apumd_cfg, "weight", {"t_bias_atom_e": np.array([5.0, 6.0])})
    for actual, expected in zip(_predict(), reference, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_restore_without_frame_parameters() -> None:
    """Mode-2 checkpoints without frame parameters omit the empty matrix."""
    from deepmd.tf.apumd.utils.network import (
        one_layer_f,
    )

    config = ApumdConfig({})
    config.numb_fparam = 0
    config.restore_fitting_net = True
    config.weight = {}
    with tf.Graph().as_default(), config.model_build(), tf.variable_scope("layer_0"):
        matrix = one_layer_f(
            [1, 8], 128, 0.0, 1.0, tf.float64, True, None, 3, True, "layer_0"
        )
        assert matrix.name == "layer_0/fweight:0"
        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            assert sess.run(matrix).shape == (0, 128)
