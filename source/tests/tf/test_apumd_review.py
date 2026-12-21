# SPDX-License-Identifier: LGPL-3.0-or-later
"""TensorFlow APUMD compression, activation and exclusion regressions."""

import importlib
import json
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.tf.apumd.data.data import (
    jdata_deepmd_input_tmp,
)
from deepmd.tf.apumd.utils.config import (
    ApumdConfig,
    apumd_cfg,
)
from deepmd.tf.common import (
    get_activation_func,
)
from deepmd.tf.descriptor import (
    se_atten,
)
from deepmd.tf.env import (
    tf,
)


def test_tanh4_derivative_at_zero() -> None:
    with tf.Graph().as_default(), tf.Session() as sess:
        x = tf.constant([-3.0, -1.0, 0.0, 1.0, 3.0], dtype=tf.float64)
        y = get_activation_func("tanh4")(x)
        (dy,) = tf.gradients(y, x)
        values, slopes = sess.run((y, dy))
    np.testing.assert_allclose(values, [-1.0, -0.8125, 0.0, 0.8125, 1.0])
    np.testing.assert_allclose(slopes, [0.0, 0.5, 1.0, 0.5, 0.0])


def test_raw_apumd_compression_derives_complete_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real compression schema up to its trainer boundary."""
    comp = importlib.import_module("deepmd.tf.entrypoints.compress")
    monkeypatch.chdir(tmp_path)
    raw = {
        "apumd": {
            "version": 1,
            "max_nnei": 128,
            "fea_size": 32,
            "net_size": 128,
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "type_map": ["Ge", "Te"],
        },
        "learning_rate": {"type": "exp", "start_lr": 0.001},
        "training": {"numb_steps": 2, "training_data": {"systems": ["GeTe"]}},
    }
    Path("raw.json").write_text(json.dumps(raw), encoding="utf8")
    monkeypatch.setattr(comp, "load_graph_def", lambda _: (object(), None))

    def missing(*args: object) -> None:
        raise comp.GraphWithoutTensorError("missing input metadata")

    def data(_cfg: dict, _rcut: int, types: list[str], _modifier: object) -> None:
        assert types == ["Ge", "Te"]

    monkeypatch.setattr(comp, "get_tensor_by_name_from_graph", missing)
    monkeypatch.setattr(comp, "is_compressed_model", lambda _: False)
    monkeypatch.setattr(comp, "get_data", data)
    monkeypatch.setattr(comp.UpdateSel, "get_min_nbor_dist", lambda *_: 1.5)

    class ReachedTrainer(Exception):
        pass

    def check_input(**kwargs: object) -> None:
        cfg = json.loads(Path("compress.json").read_text(encoding="utf8"))
        assert cfg["model"]["type_map"] == ["Ge", "Te"]
        assert cfg["model"]["descriptor"]["sel"] == 128
        assert cfg["model"]["descriptor"]["rcut"] == 6.0
        assert cfg["model"]["fitting_net"]["neuron"][0] == 128
        assert cfg["model"]["compress"]["min_nbor_dist"] == 1.5
        assert cfg["apumd"]["enable"]
        assert kwargs["is_compress"]
        raise ReachedTrainer

    monkeypatch.setattr(comp, "train", check_input)
    old = apumd_cfg.enable
    with tf.Graph().as_default(), pytest.raises(ReachedTrainer):
        comp.compress(
            input="input.pb",
            output="output.pb",
            extrapolate=5,
            step=0.01,
            frequency="-1",
            checkpoint_folder=".",
            training_script="raw.json",
            mpi_log="master",
            log_path=None,
            log_level=20,
        )
    assert apumd_cfg.enable == old


def test_qnn_smooth_exclusions_have_center_average(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inspect the masked input before the fixed-table filter is invoked."""
    monkeypatch.chdir(tmp_path)
    Path("apumd").mkdir()
    cfg = ApumdConfig(
        {**jdata_deepmd_input_tmp["apumd"], "enable": True, "quantize_descriptor": True}
    )
    with tf.Graph().as_default(), cfg.model_build():
        desc = se_atten.DescrptSeAtten(
            rcut=6.0,
            rcut_smth=0.5,
            sel=128,
            ntypes=2,
            attn_layer=0,
            smooth_type_embedding=True,
            tebd_input_mode="strip",
            exclude_types=[[0, 1]],
            set_davg_zero=False,
        )
        desc.davg = np.zeros((2, 512))
        desc.davg[:, 0] = [0.25, 0.75]
        desc.dstd = np.ones_like(desc.davg)

        def recovered(inputs: tf.Tensor, *args: object) -> tuple:
            return tf.ones_like(inputs), tf.ones(
                (1, 2, 128), dtype=desc.filter_precision
            )

        class FilterReached(Exception):
            pass

        def check(inputs: tf.Tensor, *args: object, **kwargs: object) -> None:
            with tf.Session() as sess:
                sess.run(tf.global_variables_initializer())
                avg, values = sess.run([desc.avg_looked_up, inputs])
            np.testing.assert_array_equal(avg.reshape(-1), [0.25, 0.75])
            np.testing.assert_allclose(values[0, :4], 0.25)
            raise FilterReached

        monkeypatch.setattr(se_atten, "build_recovered", recovered)
        monkeypatch.setattr(desc, "_filter", check)
        with pytest.raises(FilterReached):
            desc.build(
                tf.constant([[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]], dtype=tf.float64),
                tf.constant([[0, 1]]),
                tf.constant([2, 2, 1, 1]),
                tf.eye(3, dtype=tf.float64) * 20,
                tf.constant([], dtype=tf.int32),
                {"type_embedding": tf.ones((3, 8), dtype=tf.float64)},
            )
