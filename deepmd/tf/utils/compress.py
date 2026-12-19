# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from typing import (
    Any,
)

import numpy as np

from deepmd.tf.env import (
    tf,
)
from deepmd.tf.utils.graph import (
    get_pattern_nodes_from_graph_def,
    get_tensor_by_name_from_graph,
)

log = logging.getLogger(__name__)


def get_type_embedding(self: Any, graph: tf.Graph) -> np.ndarray:
    type_embedding = get_tensor_by_name_from_graph(graph, "t_typeebd")
    type_embedding = type_embedding.astype(self.filter_np_precision)
    return type_embedding


def get_two_side_type_embedding(
    self: Any, graph: tf.Graph, suffix: str = ""
) -> np.ndarray:
    type_embedding = get_tensor_by_name_from_graph(graph, f"t_typeebd{suffix}")
    type_embedding = type_embedding.astype(self.filter_np_precision)
    type_embedding_shape = type_embedding.shape

    type_embedding_nei = np.tile(
        np.reshape(type_embedding, [1, type_embedding_shape[0], -1]),
        [type_embedding_shape[0], 1, 1],
    )  # (ntypes) * ntypes * Y
    type_embedding_center = np.tile(
        np.reshape(type_embedding, [type_embedding_shape[0], 1, -1]),
        [1, type_embedding_shape[0], 1],
    )  # ntypes * (ntypes) * Y
    two_side_type_embedding = np.concatenate(
        [type_embedding_nei, type_embedding_center], -1
    )  # ntypes * ntypes * (Y+Y)
    two_side_type_embedding = np.reshape(
        two_side_type_embedding, [-1, two_side_type_embedding.shape[-1]]
    )
    return two_side_type_embedding


def get_extra_side_embedding_net_variable(
    self: Any,
    graph_def: tf.GraphDef,
    type_side_suffix: str,
    varialbe_name: str,
    suffix: str,
) -> dict[str, Any]:
    ret = {}
    for i in range(1, self.layer_size + 1):
        target = get_pattern_nodes_from_graph_def(
            graph_def,
            f"filter_type_all{suffix}/{varialbe_name}_{i}{type_side_suffix}",
        )
        node = target[f"filter_type_all{suffix}/{varialbe_name}_{i}{type_side_suffix}"]
        ret["layer_" + str(i)] = node
    return ret


def make_data(self: Any, xx: np.ndarray) -> np.ndarray:
    """Replay a frozen stripped type-embedding network."""
    with tf.Session() as sess:
        yy = tf.convert_to_tensor(xx)
        for layer in range(self.layer_size):
            matrix = tf.convert_to_tensor(self.matrix[f"layer_{layer + 1}"])
            bias = tf.convert_to_tensor(self.bias[f"layer_{layer + 1}"])
            hidden = self.filter_activation_fn(tf.matmul(yy, matrix) + bias)
            input_width = int(yy.shape[1])
            output_width = int(matrix.shape[1])
            if output_width == input_width:
                hidden = hidden + yy
            elif output_width == input_width * 2:
                hidden = hidden + tf.concat([yy, yy], axis=1)
            yy = hidden
        vv = sess.run(yy)
    return vv
