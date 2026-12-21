# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import re
from types import (
    SimpleNamespace,
)

from deepmd.tf.descriptor.se_atten import (
    _filter_neuron_from_graph,
)
from deepmd.tf.env import (
    tf,
)


def test_apumd_filter_neuron_is_read_from_frozen_graph() -> None:
    matrix = {
        "layer_1": tf.make_tensor_proto(np.zeros((16, 64))),
        "layer_2": tf.make_tensor_proto(np.zeros((64, 64))),
        "layer_3": tf.make_tensor_proto(np.zeros((64, 64))),
    }

    assert _filter_neuron_from_graph(matrix) == [64, 64, 64]


def test_apumd_filter_neuron_rejects_inconsistent_graph_layers() -> None:
    matrix = {
        "layer_1": tf.make_tensor_proto(np.zeros((16, 32))),
        "layer_2": tf.make_tensor_proto(np.zeros((64, 64))),
    }

    with pytest.raises(RuntimeError, match="width mismatch"):
        _filter_neuron_from_graph(matrix)


def test_apumd_equal_width_type_embedding_network_is_replayed() -> None:
    from deepmd.tf.utils.compress import (
        make_data,
    )

    matrix = {
        "layer_1": np.zeros((16, 64)),
        "layer_2": np.zeros((64, 64)),
        "layer_3": np.zeros((64, 64)),
    }
    bias = {
        "layer_1": np.zeros(64),
        "layer_2": np.zeros(64),
        "layer_3": np.zeros(64),
    }
    model = SimpleNamespace(
        filter_activation_fn=tf.nn.tanh,
        layer_size=3,
        matrix=matrix,
        bias=bias,
    )

    output = make_data(model, np.zeros((25, 16)))
    assert output.shape == (25, 64)


def test_apumd_fitting_weights_are_in_compression_pattern() -> None:
    from deepmd.tf.env import (
        FITTING_NET_PATTERN,
    )

    assert re.fullmatch(FITTING_NET_PATTERN, "layer_0/tweight")
    assert re.fullmatch(FITTING_NET_PATTERN, "layer_0/fweight")
