# SPDX-License-Identifier: LGPL-3.0-or-later
"""TF-APUMD graphs to the PyTorch backends, without TensorFlow.

The graphs are written here as GraphDef bytes, with the constants a frozen
TF-APUMD graph carries: the converter needs nothing else of TensorFlow.
"""

from __future__ import annotations

import copy
import json
import struct

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from deepmd.backend.tensorflow import (
    TensorFlowBackend,
)
from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.utils.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.pt.apumd.entrypoints.tf2pt import (
    _cast,
    _contract,
    _descriptor_activation,
    _fields,
    _fitting_activation,
    _first_layer_matrix,
    _place,
    _place_rows,
    _statistics,
    _varint,
    graph_constants,
    is_tf_apumd_graph,
    tf_apumd_model_data,
)
from deepmd.pt.model.descriptor.dpa1 import (
    DescrptDPA1 as PtDescrptDPA1,
)
from deepmd.pt.utils import (
    env as pt_env,
)

MAX_NNEI = 128
NET = 128
TEBD = 8
TYPE_MAP = ["Ge", "Te"]
SLOTS = MAX_NNEI * 4


def _encode(value: int) -> bytes:
    """A varint, as a writer puts it on the wire."""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _out(number: int, wire: int, payload: bytes) -> bytes:
    return _encode((number << 3) | wire) + payload


def _blob(number: int, data: bytes) -> bytes:
    return _out(number, 2, _encode(len(data)) + data)


def _shape(shape: tuple[int, ...]) -> bytes:
    """A TensorShapeProto of its dims; a size of zero is the default and
    stays off the wire.
    """
    return _blob(
        2,
        b"".join(
            _blob(2, _out(1, 0, _encode(size)) if size else b"") for size in shape
        ),
    )


def _tensor(dtype: int, values: bytes, shape: tuple[int, ...] = ()) -> bytes:
    """A TensorProto that carries its values in tensor_content."""
    return _out(1, 0, _encode(dtype)) + _shape(shape) + _blob(4, values)


def _floats(array: np.ndarray) -> bytes:
    return _tensor(2, np.ascontiguousarray(array, dtype="<f8").tobytes(), array.shape)


def _text(text: str) -> bytes:
    return _out(1, 0, _encode(7)) + _blob(8, text.encode())


def _node(
    name: str,
    op: str,
    inputs: tuple[str, ...] = (),
    tensor: bytes | None = None,
    text: str | None = None,
) -> bytes:
    """A NodeDef of a GraphDef; a constant keeps its value in ``value``."""
    node = _blob(1, name.encode()) + _blob(2, op.encode())
    node += b"".join(_blob(3, item.encode()) for item in inputs)
    if tensor is not None:
        node += _blob(5, _blob(1, b"value") + _blob(2, _blob(8, tensor)))
    elif text is not None:
        node += _blob(5, _blob(1, b"value") + _blob(2, _blob(8, _text(text))))
    return _blob(1, node)


def _read(tmp_path, tensors: dict[str, bytes]) -> dict:
    """What the converter reads off a graph of these constants."""
    path = tmp_path / "constants.pb"
    path.write_bytes(
        b"".join(_node(name, "Const", tensor=proto) for name, proto in tensors.items())
    )
    return graph_constants(path)


def _script(
    widths: tuple[int, ...],
    activation: str = "tanh",
    fitting: str = "tanh4",
    enable: bool = True,
    block: str = "apumd",
) -> dict:
    """The training script of a TF-APUMD model, as its graph stores it."""
    return {
        block: {
            "enable": enable,
            "version": 1,
            "max_nnei": MAX_NNEI,
            "fea_size": widths[-1],
            "net_size": NET,
            "seed": [1, 1],
        },
        "model": {
            "type_map": list(TYPE_MAP),
            "descriptor": {
                "type": "se_atten",
                "sel": MAX_NNEI,
                "rcut": 6.0,
                "rcut_smth": 0.5,
                "neuron": list(widths),
                "type_one_side": True,
                "axis_neuron": 4,
                "attn_layer": 0,
                "smooth_type_embedding": True,
                "activation_function": activation,
                "tebd_dim": TEBD,
                "tebd_input_mode": "concat",
            },
            "fitting_net": {
                "neuron": [NET, NET, NET],
                "activation_function": fitting,
                "resnet_dt": False,
            },
        },
    }


def _graph(
    path,
    widths: tuple[int, ...] = (32, 32, 32),
    *,
    activation: str = "tanh",
    fitting: str = "tanh4",
    enable: bool = True,
    block: str = "apumd",
    drop: tuple[str, ...] = (),
    rebuilt: bool = False,
    transform: bool = False,
) -> dict[str, np.ndarray]:
    """Write a frozen TF-APUMD graph and return its float constants."""
    rng = np.random.default_rng(20261211)

    def normal(*shape: int) -> np.ndarray:
        return rng.normal(scale=0.3, size=shape)

    ng = widths[-1]
    types = len(TYPE_MAP)
    constants = {
        "descrpt_attr/t_avg": np.repeat(normal(types, 1, 4), MAX_NNEI, axis=1).reshape(
            types, SLOTS
        ),
        "descrpt_attr/t_std": 1.0 + np.abs(normal(types, 4)),
        "type_embed_net/matrix_1": normal(types, TEBD),
        "type_embed_net/bias_1": normal(TEBD),
        "layer_0/matrix": normal(4 * ng, NET),
        "layer_0/tweight": normal(TEBD, NET),
        "layer_0/bias": normal(NET),
        "layer_1/matrix": normal(NET, NET),
        "layer_1/bias": normal(NET),
        "layer_2/matrix": normal(NET, NET),
        "layer_2/bias": normal(NET),
        "final_layer/matrix": normal(NET, 1),
        "final_layer/bias": normal(1),
        "fitting_attr/t_bias_atom_e": normal(types),
    }
    sizes = [1, *widths]
    for suffix, first in (("", 1), ("_two_side_ebd", 2 * TEBD)):
        for index in range(3):
            constants[f"filter_type_all/matrix_{index + 1}{suffix}"] = normal(
                first if index == 0 else sizes[index], widths[index]
            )
            constants[f"filter_type_all/bias_{index + 1}{suffix}"] = normal(
                widths[index]
            )
    if rebuilt:
        # a graph rebuilt over an older checkpoint: the layer is matrix_1 and
        # the original name belongs to a tensor of the previous layout
        constants["layer_0/matrix_1"] = constants.pop("layer_0/matrix")
        constants["layer_0/matrix"] = normal(4 * ng + TEBD, NET)
    if transform:
        constants["model_attr/model_attr/t_out_bias"] = normal(1, types, 1)
        constants["model_attr/model_attr/t_out_std"] = 1.0 + np.abs(normal(1, types, 1))
    for name in drop:
        del constants[name]

    nodes = [
        _node(name, "Const", tensor=_floats(array)) for name, array in constants.items()
    ]
    if fitting in ("tanh4", "tanh"):
        nodes.append(
            _node(f"layer_0/{fitting}/mul/x", "Const", tensor=_floats(np.zeros(())))
        )
    nodes.append(
        _node("train_attr/min_nbor_dist", "Const", tensor=_floats(np.array(1.75)))
    )
    nodes.append(_node("model_attr/tmap", "Const", text=" ".join(TYPE_MAP)))
    nodes.append(
        _node(
            "train_attr/training_script",
            "Const",
            text=json.dumps(_script(widths, activation, fitting, enable, block)),
        )
    )
    # the unary op of the embedding layers, as the graph wires it
    unary = {
        "tanh": ("Tanh",),
        "sigmoid": ("Sigmoid",),
        "silu": ("Sigmoid", "Mul"),
        "both": ("Sigmoid", "Mul", "Tanh"),
    }.get(activation, ())
    for op in unary:
        nodes.append(
            _node(
                f"filter_type_all/{op}",
                op,
                inputs=(
                    ("filter_type_all/BiasAdd", "filter_type_all/Sigmoid")
                    if op == "Mul"
                    else ("filter_type_all/BiasAdd",)
                ),
            )
        )
    path.write_bytes(b"".join(nodes))
    return constants


def test_varint_reads_the_wire_format():
    numbers = (0, 1, 127, 128, 300, 2**32 + 5)
    stream = bytes.fromhex("00 01 7f 80 01 ac 02 85 80 80 80 10")
    position = 0
    for value in numbers:
        read, position = _varint(stream, position)
        assert read == value
    assert position == len(stream)


def test_fields_walk_a_message():
    message = _out(1, 0, _encode(300)) + _out(2, 1, b"\x00" * 8) + _blob(3, b"abc")
    fields = list(_fields(message, 0, len(message)))
    assert fields[0] == (1, 0, 300)
    assert fields[1] == (2, 1, b"\x00" * 8)
    start, end = fields[2][2]
    assert (fields[2][0], message[start:end]) == (3, b"abc")


@pytest.mark.parametrize("dtype, code", [(np.float32, 1), (np.float64, 2)])
def test_a_tensor_is_read_from_its_content(tmp_path, dtype, code):
    array = np.arange(24, dtype=dtype).reshape(2, 3, 4)
    ((read_code, shape, read),) = _read(
        tmp_path, {"w": _tensor(code, array.tobytes(), array.shape)}
    ).values()
    assert (read_code, shape) == (code, [2, 3, 4])
    np.testing.assert_array_equal(read, array)


def test_a_size_of_zero_is_not_on_the_wire(tmp_path):
    ((_, shape, read),) = _read(
        tmp_path, {"empty": _tensor(2, b"", (2, 0, 4))}
    ).values()
    assert shape == [2, 0, 4]
    assert read.shape == (2, 0, 4)


def test_packed_and_unpacked_values_are_read(tmp_path):
    packed = (
        _out(1, 0, _encode(1))
        + _shape((3,))
        + _blob(5, np.array([1.0, 2.0, 3.0], dtype="<f4").tobytes())
    )
    unpacked = (
        _out(1, 0, _encode(2))
        + _shape((2,))
        + _out(6, 1, struct.pack("<d", 2.5))
        + _out(6, 1, struct.pack("<d", -0.5))
    )
    read = _read(tmp_path, {"packed": packed, "unpacked": unpacked})
    np.testing.assert_array_equal(read["packed"][2], [1.0, 2.0, 3.0])
    assert read["packed"][0] == 1
    np.testing.assert_array_equal(read["unpacked"][2], [2.5, -0.5])


def test_one_value_stands_for_a_tensor_of_equal_values(tmp_path):
    ((_, shape, read),) = _read(
        tmp_path, {"same": _tensor(2, struct.pack("<d", 0.25), (2, 3))}
    ).values()
    assert shape == [2, 3]
    np.testing.assert_array_equal(read, np.full((2, 3), 0.25))


def test_a_tensor_that_does_not_add_up_is_left_unread(tmp_path):
    ((_, shape, read),) = _read(
        tmp_path, {"short": _tensor(2, struct.pack("<dd", 1.0, 2.0), (2, 3))}
    ).values()
    assert (shape, read) == ([2, 3], None)


def test_a_tensor_of_another_dtype_is_left_unread(tmp_path):
    ((dtype, shape, read),) = _read(
        tmp_path, {"count": _tensor(3, struct.pack("<ii", 2, 3), (2,))}
    ).values()
    assert (dtype, shape, read) == (3, [2], None)


def test_a_string_tensor_is_a_list_of_bytes(tmp_path):
    ((dtype, shape, read),) = _read(tmp_path, {"name": _text("Ge Te")}).values()
    assert (dtype, shape, read) == (7, [1], [b"Ge Te"])


def test_a_graph_with_its_weights_is_a_tf_apumd_graph(tmp_path):
    graph = tmp_path / "model.pb"
    _graph(graph)
    assert is_tf_apumd_graph(graph)


@pytest.mark.parametrize(
    "case",
    [
        "another suffix",
        "no node name",
        "not enabled",
        "a legacy block not enabled",
        "a marker missing",
    ],
)
def test_anything_else_is_not_a_tf_apumd_graph(tmp_path, case):
    graph = tmp_path / "model.pb"
    if case == "another suffix":
        graph = tmp_path / "model.pth"
        _graph(graph)
    elif case == "no node name":
        graph.write_bytes(_node("oar/weight", "Const", tensor=_floats(np.zeros(2))))
    elif case == "not enabled":
        _graph(graph, enable=False)
    elif case == "a legacy block not enabled":
        _graph(graph, enable=False, block="nvnmd")
    else:
        _graph(graph, drop=("filter_type_all/matrix_1_two_side_ebd",))
    assert not is_tf_apumd_graph(graph)


@pytest.mark.parametrize("block", ["nvnmd", "apu"])
def test_a_legacy_block_name_is_the_same_contract(block):
    size, widths, type_map, rcut, rcut_smth = _contract(
        _script((8, 16, 32), block=block), "Ge Te"
    )
    assert size == (MAX_NNEI, 32, NET)
    assert widths == [8, 16, 32]
    assert type_map == TYPE_MAP
    assert (rcut, rcut_smth) == (6.0, 0.5)


@pytest.mark.parametrize("block", ["nvnmd", "apu"])
def test_a_graph_of_a_legacy_block_name_converts(tmp_path, block):
    graph = tmp_path / "model.pb"
    _graph(graph, block=block)
    assert is_tf_apumd_graph(graph)
    descriptor = tf_apumd_model_data(graph)["model"]["descriptor"]
    assert descriptor["apumd_pad_slots"] is True


def test_the_contract_comes_from_the_script():
    size, widths, type_map, rcut, rcut_smth = _contract(_script((8, 16, 32)), "Ge Te")
    assert size == (MAX_NNEI, 32, NET)
    assert widths == [8, 16, 32]
    assert type_map == TYPE_MAP
    assert (rcut, rcut_smth) == (6.0, 0.5)


def test_the_type_map_comes_from_the_graph_when_the_script_has_none():
    script = _script((32, 32, 32))
    del script["model"]["type_map"]
    assert _contract(script, "Ge Te")[2] == TYPE_MAP


@pytest.mark.parametrize(
    "section, key, value, message",
    [
        ("apumd", "enable", False, "does not enable apumd"),
        ("descriptor", "type", "se_e2_a", "descriptor type"),
        ("descriptor", "type_one_side", False, "type_one_side"),
        ("descriptor", "smooth_type_embedding", False, "smooth_type_embedding"),
        ("descriptor", "attn_layer", 1, "attention layers"),
        ("descriptor", "axis_neuron", 8, "attention layers"),
    ],
)
def test_what_the_pt_model_does_not_evaluate_is_refused(section, key, value, message):
    script = _script((32, 32, 32))
    target = script["apumd"] if section == "apumd" else script["model"]["descriptor"]
    target[key] = value
    with pytest.raises(ValueError, match=message):
        _contract(script, "Ge Te")


def test_only_three_layers_of_one_fitting_width_convert():
    with pytest.raises(ValueError, match=r"descriptor.neuron"):
        _contract(_script((32, 32)), "Ge Te")
    script = _script((32, 32, 32))
    script["model"]["fitting_net"]["neuron"] = [NET, NET, 64]
    with pytest.raises(ValueError, match=r"fitting_net.neuron"):
        _contract(script, "Ge Te")


def test_a_script_without_cutoffs_is_refused():
    script = _script((32, 32, 32))
    del script["model"]["descriptor"]["rcut_smth"]
    with pytest.raises(ValueError, match="names no cutoff"):
        _contract(script, "Ge Te")


def test_the_statistics_of_either_layout_are_one_value_per_slot():
    rng = np.random.default_rng(5)
    full = np.repeat(rng.normal(size=(2, 1, 4)), MAX_NNEI, axis=1).reshape(2, SLOTS)
    shape = (2, MAX_NNEI, 4)
    np.testing.assert_array_equal(_statistics(full, shape, "t"), full.reshape(shape))
    np.testing.assert_array_equal(
        _statistics(full[:, :4], shape, "t"), full.reshape(shape)
    )


def test_slot_dependent_statistics_are_refused():
    with pytest.raises(ValueError, match="slot-independent"):
        _statistics(np.arange(2 * SLOTS, dtype=float), (2, MAX_NNEI, 4), "t")


def test_statistics_of_another_size_are_refused():
    with pytest.raises(ValueError, match="neither"):
        _statistics(np.zeros(7), (2, MAX_NNEI, 4), "t")


def test_a_constant_takes_the_shape_of_its_slot():
    np.testing.assert_array_equal(
        _place(np.arange(6.0), (2, 3), "w"), np.arange(6.0).reshape(2, 3)
    )
    with pytest.raises(ValueError, match="does not match the PT slot"):
        _place(np.zeros(5), (2, 3), "w")


def test_the_rows_of_the_padding_type_are_zero():
    got = _place_rows(np.arange(4.0).reshape(2, 2), (3, 2), "w")
    np.testing.assert_array_equal(got, [[0, 1], [2, 3], [0, 0]])
    with pytest.raises(ValueError, match="does not fit the PT slot"):
        _place_rows(np.zeros((4, 2)), (3, 2), "w")
    with pytest.raises(ValueError, match="does not fit the PT slot"):
        _place_rows(np.zeros((2, 3)), (3, 2), "w")


def test_the_cast_reaches_every_float_array_and_nothing_else():
    model = {
        "a": np.zeros(3),
        "b": {"c": np.ones((2, 2)), "d": [np.full(2, 2.0)]},
        "e": np.arange(3),
        "f": "text",
    }
    got = _cast(model, "float32")
    assert got["a"].dtype == np.float32
    assert got["b"]["c"].dtype == np.float32
    assert got["b"]["d"][0].dtype == np.float32
    assert got["e"].dtype == np.int64
    assert got["f"] == "text"


def test_the_fitting_activation_is_read_from_the_graph(tmp_path):
    graph = tmp_path / "tanh4.pb"
    _graph(graph)
    assert _fitting_activation(graph_constants(graph)) == "tanh4"
    graph = tmp_path / "tanh.pb"
    _graph(graph, fitting="tanh")
    assert _fitting_activation(graph_constants(graph)) == "tanh"
    graph = tmp_path / "gelu.pb"
    _graph(graph, fitting="gelu")
    with pytest.raises(ValueError, match="unknown activation"):
        _fitting_activation(graph_constants(graph))


@pytest.mark.parametrize(
    "activation, expected",
    [("tanh", "tanh"), ("silu", "silu"), ("sigmoid", "sigmoid")],
)
def test_the_embedding_activation_is_read_from_the_nodes(
    tmp_path, activation, expected
):
    graph = tmp_path / f"{activation}.pb"
    _graph(graph, activation=activation)
    assert _descriptor_activation(graph) == expected


@pytest.mark.parametrize("activation", ["none", "both"])
def test_an_unknown_embedding_activation_is_refused(tmp_path, activation):
    graph = tmp_path / "x.pb"
    _graph(graph, activation=activation)
    with pytest.raises(ValueError, match="the embedding net applies"):
        _descriptor_activation(graph)


def test_the_first_layer_is_told_by_its_rows():
    matrix = np.arange(6.0).reshape(2, 3)
    constants = {
        "layer_0/matrix": (2, (), np.zeros((5, 3))),
        "layer_0/matrix_1": (2, (), matrix),
    }
    np.testing.assert_array_equal(_first_layer_matrix(constants, 2), matrix)
    constants["layer_0/matrix"] = (2, (), matrix)
    with pytest.raises(ValueError, match="expected one matrix"):
        _first_layer_matrix(constants, 2)
    with pytest.raises(ValueError, match="expected one matrix"):
        _first_layer_matrix({"layer_0/matrix": (2, (), np.zeros((5, 3)))}, 2)


def _variables(network: dict, index: int) -> dict:
    return network["layers"][index]["@variables"]


def test_the_weights_move_by_name(tmp_path):
    constants = _graph(tmp_path / "model.pb")
    data = tf_apumd_model_data(tmp_path / "model.pb")
    assert data["backend"] == "PyTorch"
    # TF evaluates a dense neighbor list
    assert data["lower_input_kind"] == "nlist"
    assert data["@variables"] == {"min_nbor_dist": 1.75}
    script = data["model_def_script"]
    assert script["descriptor"]["apumd_pad_slots"] is True
    assert script["descriptor"]["activation_function"] == "tanh"
    assert script["descriptor"]["precision"] == "float64"
    assert script["fitting_net"]["activation_function"] == "tanh4"
    assert script["type_map"] == TYPE_MAP

    model = data["model"]
    descriptor = model["descriptor"]
    np.testing.assert_array_equal(
        descriptor["@variables"]["davg"],
        constants["descrpt_attr/t_avg"].reshape(2, MAX_NNEI, 4),
    )
    np.testing.assert_array_equal(
        descriptor["@variables"]["dstd"],
        np.broadcast_to(
            constants["descrpt_attr/t_std"].reshape(2, 1, 4), (2, MAX_NNEI, 4)
        ),
    )
    embedding = _variables(descriptor["type_embedding"]["embedding"], 0)
    np.testing.assert_array_equal(embedding["w"], constants["type_embed_net/matrix_1"])
    np.testing.assert_array_equal(embedding["b"], constants["type_embed_net/bias_1"])
    for name, suffix in (("embeddings", ""), ("embeddings_strip", "_two_side_ebd")):
        for index, layer in enumerate(descriptor[name]["networks"][0]["layers"]):
            assert (
                layer["@variables"]["w"].shape
                == constants[f"filter_type_all/matrix_{index + 1}{suffix}"].shape
            )
            np.testing.assert_array_equal(
                layer["@variables"]["w"],
                constants[f"filter_type_all/matrix_{index + 1}{suffix}"],
            )
            np.testing.assert_array_equal(
                layer["@variables"]["b"],
                constants[f"filter_type_all/bias_{index + 1}{suffix}"],
            )
    fitting = model["fitting"]
    layers = fitting["nets"]["networks"][0]["layers"]
    # the type-embedding branch of TF's first layer sits behind its rows
    np.testing.assert_array_equal(
        layers[0]["@variables"]["w"],
        np.vstack([constants["layer_0/matrix"], constants["layer_0/tweight"]]),
    )
    np.testing.assert_array_equal(
        layers[0]["@variables"]["b"], constants["layer_0/bias"]
    )
    for index, stem in enumerate(("layer_1", "layer_2", "final_layer"), start=1):
        np.testing.assert_array_equal(
            layers[index]["@variables"]["w"], constants[f"{stem}/matrix"]
        )
        np.testing.assert_array_equal(
            layers[index]["@variables"]["b"], constants[f"{stem}/bias"]
        )
    np.testing.assert_array_equal(
        fitting["@variables"]["bias_atom_e"],
        constants["fitting_attr/t_bias_atom_e"].reshape(2, 1),
    )
    # a graph frozen before the output transform amounts to the identity
    np.testing.assert_array_equal(model["@variables"]["out_bias"], np.zeros((1, 2, 1)))
    np.testing.assert_array_equal(model["@variables"]["out_std"], np.ones((1, 2, 1)))


def test_an_output_transform_moves_too(tmp_path):
    constants = _graph(tmp_path / "model.pb", transform=True)
    variables = tf_apumd_model_data(tmp_path / "model.pb")["model"]["@variables"]
    np.testing.assert_array_equal(
        variables["out_bias"], constants["model_attr/model_attr/t_out_bias"]
    )
    np.testing.assert_array_equal(
        variables["out_std"], constants["model_attr/model_attr/t_out_std"]
    )


def test_a_rebuilt_graph_finds_its_first_layer_by_its_rows(tmp_path):
    constants = _graph(tmp_path / "model.pb", rebuilt=True)
    data = tf_apumd_model_data(tmp_path / "model.pb")
    first = _variables(data["model"]["fitting"]["nets"]["networks"][0], 0)
    np.testing.assert_array_equal(
        first["w"],
        np.vstack([constants["layer_0/matrix_1"], constants["layer_0/tweight"]]),
    )


def test_an_embedding_net_of_growing_widths_keeps_its_widths(tmp_path):
    """Such a net is no plain net of its last width: it cannot be padded."""
    _graph(tmp_path / "model.pb", (8, 16, 32))
    data = tf_apumd_model_data(tmp_path / "model.pb")
    assert data["model_def_script"]["descriptor"]["neuron"] == [8, 16, 32]
    layers = data["model"]["descriptor"]["embeddings"]["networks"][0]["layers"]
    assert [tuple(layer["@variables"]["w"].shape) for layer in layers] == [
        (1, 8),
        (8, 16),
        (16, 32),
    ]


def test_the_embedding_nets_keep_the_activation_of_the_graph(tmp_path):
    _graph(tmp_path / "model.pb", activation="silu")
    script = tf_apumd_model_data(tmp_path / "model.pb")["model_def_script"]
    assert script["descriptor"]["activation_function"] == "silu"
    assert script["fitting_net"]["activation_function"] == "tanh4"


def test_the_precision_is_the_one_of_the_environment(tmp_path, monkeypatch):
    constants = _graph(tmp_path / "model.pb")

    def averages(data: dict) -> np.ndarray:
        return data["model"]["descriptor"]["@variables"]["davg"]

    assert averages(tf_apumd_model_data(tmp_path / "model.pb")).dtype == np.float64
    monkeypatch.setattr(pt_env, "GLOBAL_PT_FLOAT_PRECISION", torch.float32)
    data = tf_apumd_model_data(tmp_path / "model.pb")
    script = data["model_def_script"]
    assert script["descriptor"]["precision"] == "float32"
    assert script["fitting_net"]["precision"] == "float32"
    got = averages(data)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(
        got, constants["descrpt_attr/t_avg"].reshape(got.shape).astype(np.float32)
    )


def test_the_tf_backend_hands_an_apumd_graph_to_the_converter(tmp_path, monkeypatch):
    def refused(path, *args, **kwargs):
        raise AssertionError("the generic serializer must not read a TF-APUMD graph")

    # the generic serializer of the backend needs TensorFlow
    serialization = pytest.importorskip("deepmd.tf.utils.serialization")
    monkeypatch.setattr(serialization, "serialize_from_file", refused)
    graph = tmp_path / "model.pb"
    _graph(graph)
    data = TensorFlowBackend().serialize_hook(graph)
    assert data["model_def_script"]["descriptor"]["apumd_pad_slots"] is True


def test_the_tf_backend_hands_any_other_graph_to_the_generic_serializer(
    tmp_path, monkeypatch
):
    plain = tmp_path / "plain.pb"
    serialization = pytest.importorskip("deepmd.tf.utils.serialization")
    plain.write_bytes(_node("oar/weight", "Const", tensor=_floats(np.zeros(2))))
    monkeypatch.setattr(
        serialization, "serialize_from_file", lambda path: {"generic": path}
    )
    assert TensorFlowBackend().serialize_hook(plain) == {"generic": plain}


def test_a_converted_model_evaluates_alike_in_pt_and_the_reference(tmp_path):
    _graph(tmp_path / "model.pb")
    descriptor = tf_apumd_model_data(tmp_path / "model.pb")["model"]["descriptor"]
    rng = np.random.default_rng(3)
    coord = rng.uniform(-2.0, 2.0, size=(1, 4, 3))
    atype = rng.integers(0, 2, size=(1, 4)).astype(np.int64)
    coord_ext, atype_ext, mapping, nlist = extend_input_and_build_neighbor_list(
        coord, atype, 6.0, [MAX_NNEI], mixed_types=True, box=None
    )
    reference = DescrptDPA1.deserialize(copy.deepcopy(descriptor)).call(
        coord_ext, atype_ext, nlist, mapping
    )
    converted = PtDescrptDPA1.deserialize(copy.deepcopy(descriptor))
    got = converted(
        torch.as_tensor(coord_ext),
        torch.as_tensor(atype_ext),
        torch.as_tensor(nlist),
        torch.as_tensor(mapping),
    )
    np.testing.assert_allclose(
        got[0].detach().numpy(), reference[0], rtol=1e-12, atol=1e-12
    )
