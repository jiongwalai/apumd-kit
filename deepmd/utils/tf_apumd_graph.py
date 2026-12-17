# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read frozen APUMD GraphDefs without loading a training backend."""

import json
import logging
from collections.abc import (
    Iterator,
)
from os import (
    PathLike,
)
from typing import (
    Any,
)

import numpy as np

log = logging.getLogger(__name__)

_Constant = tuple[int, list[int], np.ndarray | list[bytes] | None]

_DT = {1: np.float32, 2: np.float64}  # the float constants that are read
_DT_STRING = 7
_MARKERS = ("layer_0/tweight", "filter_type_all/matrix_1_two_side_ebd")


def _varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _fields(buf: bytes, start: int, end: int) -> Iterator[tuple[int, int, Any]]:
    """Yield (field number, wire type, value) of a protobuf message."""
    pos = start
    while pos < end:
        key, pos = _varint(buf, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
        elif wire == 1:
            value = buf[pos : pos + 8]
            pos += 8
        elif wire == 2:
            length, pos = _varint(buf, pos)
            value = (pos, pos + length)
            pos += length
        elif wire == 5:
            value = buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield number, wire, value


def _tensor(buf: bytes, start: int, end: int) -> _Constant:
    """Decode a TensorProto: (dtype, shape, array).

    Float and string constants come decoded (a string as a list of bytes);
    a constant of any other dtype comes as (dtype, shape, None).
    """
    dtype = 0
    dims = []
    content = None
    values = []
    for number, wire, value in _fields(buf, start, end):
        if number == 1 and wire == 0:
            dtype = value
        elif number == 2 and wire == 2:
            for _, dim_wire, dim in _fields(buf, *value):
                if dim_wire != 2:
                    continue
                # A size of 0 is the protobuf default and is not on the wire.
                size = 0
                for size_number, size_wire, size_value in _fields(buf, *dim):
                    if size_number == 1 and size_wire == 0:
                        size = (
                            size_value - (1 << 64) if size_value >> 63 else size_value
                        )
                dims.append(size)
        elif number == 4 and wire == 2:
            content = buf[value[0] : value[1]]
        elif number in (5, 6) and wire == 2:  # packed float and double
            values.append(buf[value[0] : value[1]])
        elif number in (5, 6) and wire in (5, 1):  # one unpacked value
            values.append(value)
        elif number == 8 and wire == 2:
            values.append(buf[value[0] : value[1]])
    if dtype == _DT_STRING:
        # One string: in string_val; several: in tensor_content.
        return dtype, [len(values)], list(values) if values else [content or b""]
    if dtype not in _DT:
        return dtype, list(dims), None
    item = np.dtype(_DT[dtype]).newbyteorder("<")
    if content is not None:
        array = np.frombuffer(content, dtype=item)
    elif values:
        array = np.concatenate([np.frombuffer(piece, dtype=item) for piece in values])
    else:
        array = np.zeros(0, dtype=item)
    expected = int(np.prod(dims, dtype=np.int64)) if dims else 1
    if array.size == 1 and expected > 1:
        # TensorFlow stores a tensor whose values are all equal as one value.
        array = np.broadcast_to(array, dims)
    if array.size != expected:
        log.debug(
            "tf2pt: the float constant of dtype %d holds %d values for the "
            "shape %s; it is left unread",
            dtype,
            array.size,
            dims,
        )
        return dtype, list(dims), None
    return (
        dtype,
        list(dims),
        np.ascontiguousarray(array.reshape(dims) if dims else array.reshape(())),
    )


def _nodes(
    model_file: str | PathLike[str],
) -> Iterator[tuple[str, str, list[tuple[int, int]], list[str]]]:
    """Yield (name, op, attribute entries, inputs) of every node of a frozen
    graph.

    An attribute entry is the (start, end) span of a ``map<string,
    AttrValue>`` entry; an input is the name of a tensor as the graph writes
    it (``node``, ``node:output``, ``^node`` for a control dependency).
    """
    with open(model_file, "rb") as handle:
        buf = handle.read()
    for number, wire, value in _fields(buf, 0, len(buf)):
        if number != 1 or wire != 2:  # GraphDef.node
            continue
        name = op = ""
        entries = []
        inputs = []
        for node_number, node_wire, node_value in _fields(buf, *value):
            if node_number == 1 and node_wire == 2:
                name = buf[node_value[0] : node_value[1]].decode("utf-8", "replace")
            elif node_number == 2 and node_wire == 2:
                op = buf[node_value[0] : node_value[1]].decode("utf-8", "replace")
            elif node_number == 3 and node_wire == 2:
                inputs.append(
                    buf[node_value[0] : node_value[1]].decode("utf-8", "replace")
                )
            elif node_number == 5 and node_wire == 2:
                entries.append(node_value)
        yield name, op, entries, inputs


def graph_constants(model_file: str | PathLike[str]) -> dict[str, _Constant]:
    """Every constant of a frozen graph: name -> (dtype, shape, array).

    The node names are the ones of the file, not of any import scope.
    """
    with open(model_file, "rb") as handle:
        buf = handle.read()
    constants = {}
    for name, _, entries, _ in _nodes(model_file):
        for entry in entries:
            for entry_number, entry_wire, attribute in _fields(buf, *entry):
                if entry_number != 2 or entry_wire != 2:  # map.value
                    continue
                for attr_number, attr_wire, attr_value in _fields(buf, *attribute):
                    if attr_number == 8 and attr_wire == 2:  # AttrValue.tensor
                        constants[name] = _tensor(buf, *attr_value)
    return constants


def _scalar(constants: dict[str, _Constant], name: str) -> float | None:
    item = constants.get(name)
    if item is None:
        return None
    if item[2] is None:
        raise ValueError(f"the constant {name} of the graph is not a float tensor")
    array = np.asarray(item[2], dtype=np.float64)
    return array.reshape(-1)[0].item() if array.size else None


def _string(constants: dict[str, _Constant], name: str) -> str:
    item = constants.get(name)
    if item is None or not isinstance(item[2], list) or not item[2]:
        return ""
    return bytes(item[2][0]).decode("utf-8", "replace")


# The block a training script enables the APUMD path with was renamed over the
# project's life: ``nvnmd`` and ``apu`` precede ``apumd`` in the frozen graphs
# of the archive, with the same keys and the same weights in the graph.
_APUMD_BLOCKS = ("apumd", "nvnmd", "apu")


def _apumd_block(script: dict) -> dict:
    """The APUMD block of a training script, under any of its names."""
    for name in _APUMD_BLOCKS:
        block = script.get(name)
        if block:
            return dict(block)
    return {}


def is_tf_apumd_graph(model_file: str | PathLike[str]) -> bool:
    """Whether the file is a frozen TF-APUMD model that carries its weights."""
    if not str(model_file).endswith(".pb"):
        return False
    try:
        with open(model_file, "rb") as handle:
            # The node name occurs in a TF-APUMD graph only; every other
            # graph is handed on without the parse below.
            if b"layer_0/tweight" not in handle.read():
                return False
        constants = graph_constants(model_file)
        script = json.loads(_string(constants, "train_attr/training_script") or "{}")
    except Exception:
        return False
    enabled = bool(_apumd_block(script).get("enable"))
    return enabled and all(name in constants for name in _MARKERS)
