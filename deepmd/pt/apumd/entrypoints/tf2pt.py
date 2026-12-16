# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Frozen TF-APUMD graphs to the PyTorch backends, without TensorFlow.

A TF-APUMD graph (``apumd.enable`` in its training script) and the PT model
of the same contract evaluate the same descriptor with two layouts and one
difference:

* the weights move by name; the type-embedding branch of TF's first fitting
  layer (``layer_0/tweight``) becomes the trailing rows of the PT first
  layer. An embedding net of growing widths (the earlier template,
  ``[8, 16, 32]``) keeps its widths: such a net adds the duplicated input
  to every layer whose width doubles (:math:`y = \\tanh(xW+b) + [x;x]`), so
  it is no plain three-layer net of the last width and cannot be padded
  into one;
* the activations come from the graph, not from the PT template of the
  contract: the fitting net by its nodes (``tanh4``), the embedding nets by
  the unary op their layers apply (``tanh``, or ``silu`` where the layer
  multiplies the sigmoid by its own input);
* TF evaluates every slot of the neighbor list, so a slot beyond the real
  neighbors of a center adds a constant row to the moment. The PT model
  carries the term behind ``apumd_pad_slots``.

The graph is read by hand (the protobuf wire format), so the conversion
needs neither TensorFlow nor a trained template. :func:`tf_apumd_model_data`
returns the dictionary the PT backends deserialize, and
``dp convert-backend model.pb model.pth`` (or ``.pte`` / ``.pt2``) goes
through it for a TF-APUMD source. The model comes in the float precision
of the environment (``DP_INTERFACE_PREC``).
"""

import json
import logging
import os
from copy import (
    deepcopy,
)

import numpy as np

log = logging.getLogger(__name__)

_DT = {1: np.float32, 2: np.float64}  # the float constants that are read
_DT_STRING = 7
_MARKERS = ("layer_0/tweight", "filter_type_all/matrix_1_two_side_ebd")


def _varint(buf, pos):
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _fields(buf, start, end):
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


def _tensor(buf, start, end):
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


def _nodes(model_file):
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


def graph_constants(model_file):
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


def _scalar(constants, name):
    item = constants.get(name)
    if item is None:
        return None
    if item[2] is None:
        raise ValueError(f"the constant {name} of the graph is not a float tensor")
    array = np.asarray(item[2], dtype=np.float64)
    return array.reshape(-1)[0].item() if array.size else None


def _string(constants, name):
    item = constants.get(name)
    if item is None or not isinstance(item[2], list) or not item[2]:
        return ""
    return bytes(item[2][0]).decode("utf-8", "replace")


# The block a training script enables the APUMD path with was renamed over the
# project's life: ``nvnmd`` and ``apu`` precede ``apumd`` in the frozen graphs
# of the archive, with the same keys and the same weights in the graph.
_APUMD_BLOCKS = ("apumd", "nvnmd", "apu")


def _apumd_block(script):
    """The APUMD block of a training script, under any of its names."""
    for name in _APUMD_BLOCKS:
        block = script.get(name)
        if block:
            return dict(block)
    return {}


def is_tf_apumd_graph(model_file):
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


def _float(constants, name):
    if name not in constants:
        raise KeyError(name)
    if constants[name][2] is None:
        raise ValueError(f"the constant {name} of the graph is not a float tensor")
    return np.asarray(constants[name][2], dtype=np.float64)


def _place(value, shape, name):
    """``value`` in the PT slot of the same number of elements."""
    value = np.asarray(value, dtype=np.float64)
    shape = [int(x) for x in shape]
    if value.size != int(np.prod(shape)):
        raise ValueError(
            f"the TF constant {name} of shape {list(value.shape)} does not "
            f"match the PT slot {shape}"
        )
    return value.reshape(shape)


def _place_rows(value, shape, name):
    """``value`` in the PT slot, whose trailing rows are zero.

    PT keeps a row for the padding type; the graph of TF concatenates a row
    of zeros for it.
    """
    value = np.asarray(value, dtype=np.float64)
    shape = [int(x) for x in shape]
    if value.ndim != 2 or shape[1] != value.shape[1] or shape[0] < value.shape[0]:
        raise ValueError(
            f"the TF constant {name} of shape {list(value.shape)} does not "
            f"fit the PT slot {shape}"
        )
    out = np.zeros(shape, dtype=np.float64)
    out[: value.shape[0]] = value
    return out


def _statistics(value, shape, name):
    """The per-type statistics of TF in the slot-independent PT layout."""
    value = np.asarray(value, dtype=np.float64).reshape(-1)
    ntypes, nnei, four = [int(x) for x in shape]
    if value.size == ntypes * nnei * four:
        slots = value.reshape(ntypes, nnei, four)
    elif value.size == ntypes * four:
        slots = np.broadcast_to(value.reshape(ntypes, 1, four), (ntypes, nnei, four))
    else:
        raise ValueError(
            f"the TF constant {name} holds {value.size} values, neither "
            f"{ntypes * nnei * four} nor {ntypes * four}"
        )
    if not np.all(slots == slots[:, :1, :]):
        raise ValueError(f"the TF constant {name} is not slot-independent")
    return np.ascontiguousarray(slots)


def _fitting_activation(constants):
    """The activation of the fitting net, read from the graph itself (a
    script may say ``tanh`` while the graph evaluates tanh4).
    """
    names = list(constants)
    if any(name.startswith("layer_0/tanh4") for name in names):
        return "tanh4"
    if any(name.startswith(("layer_0/Tanh", "layer_0/tanh/")) for name in names):
        return "tanh"
    raise ValueError("the fitting net of the graph uses an unknown activation")


def _tensor_name(name):
    """The node an input name refers to: no output index, no control mark."""
    return name.lstrip("^").split(":")[0]


def _descriptor_activation(model_file):
    """The activation of the embedding nets, read from the nodes of the graph.

    The unary op the layers apply tells ``tanh`` from ``sigmoid``, and a
    sigmoid that the layer multiplies with its own input is ``silu``. The
    training script is not asked: the graph is what was frozen.
    """
    unary = {}
    ops = set()
    products = []
    for name, op, _, inputs in _nodes(model_file):
        if not name.startswith("filter_type_all/"):
            continue
        if op in ("Tanh", "Sigmoid"):
            ops.add(op)
            unary[name] = {_tensor_name(item) for item in inputs}
        elif op == "Mul":
            products.append({_tensor_name(item) for item in inputs})
    if len(ops) != 1:
        raise ValueError(
            "unsupported TF-APUMD graph: the embedding net applies %s; tanh "
            "and silu are supported"
            % (" and ".join(sorted(ops)) or "neither tanh nor sigmoid")
        )
    if "Tanh" in ops:
        return "tanh"
    for name, inputs in unary.items():
        if not any(
            name in product and (product - {name}) & inputs for product in products
        ):
            return "sigmoid"
    return "silu"


def _first_layer_matrix(constants, rows):
    """The matrix of TF's first fitting layer: the descriptor rows.

    A graph rebuilt over an older checkpoint may name it ``matrix_1`` (the
    original name then belongs to a tensor of the previous layout), so the
    matrix is told by its row count, not by its name.
    """
    candidates = [
        name
        for name, item in constants.items()
        if name.startswith("layer_0/matrix")
        and item[2] is not None
        and item[2].ndim == 2
        and item[2].shape[0] == rows
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"the first fitting layer of the graph: expected one matrix of "
            f"{rows} rows, found {candidates}"
        )
    return _float(constants, candidates[0])


def _cast(obj, dtype):
    """Every float array of a serialized model in ``dtype``."""
    if isinstance(obj, dict):
        return {key: _cast(value, dtype) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cast(value, dtype) for value in obj)
    if isinstance(obj, np.ndarray) and obj.dtype.kind == "f":
        return obj.astype(dtype)
    return obj


def _contract(script, type_map_file):
    """What the graph's script fixes: the contract size, the widths of the
    descriptor net, the type map and the cutoffs.
    """
    model = dict(script.get("model") or {})
    apumd = _apumd_block(script)
    descriptor = dict(model.get("descriptor") or {})
    fitting = dict(script.get("fitting_net") or model.get("fitting_net") or {})
    if not apumd.get("enable"):
        raise ValueError("the training script of the graph does not enable apumd")
    if descriptor.get("type") != "se_atten":
        raise ValueError(
            f"unsupported TF-APUMD graph: descriptor type {descriptor.get('type')!r}"
        )
    for key in ("type_one_side", "smooth_type_embedding"):
        if descriptor.get(key, descriptor.get("smooth_type_embdding")) is not True:
            raise ValueError(
                f"unsupported TF-APUMD graph: descriptor.{key} must be true"
            )
    if (
        int(descriptor.get("attn_layer", 0)) != 0
        or int(descriptor.get("axis_neuron", 4)) != 4
    ):
        raise ValueError("unsupported TF-APUMD graph: attention layers or axis_neuron")

    widths = [int(x) for x in descriptor["neuron"]]
    hidden = [int(x) for x in fitting["neuron"]]
    if len(widths) != 3 or len(hidden) != 3 or len(set(hidden)) != 1:
        raise ValueError(
            "unsupported TF-APUMD graph: descriptor.neuron "
            f"{widths}, fitting_net.neuron {hidden}"
        )
    # The contract is told by the last width of the descriptor net, the
    # width of the fitting net and the slot count; the intermediate widths
    # stay those of the graph.
    size = (int(apumd["max_nnei"]), widths[-1], hidden[0])

    type_map = list(model.get("type_map") or apumd.get("type_map") or [])
    if not type_map:
        type_map = type_map_file.split()
    rcut = apumd.get("rcut", descriptor.get("rcut"))
    rcut_smth = apumd.get("rcut_smth", descriptor.get("rcut_smth"))
    if rcut is None or rcut_smth is None:
        raise ValueError("the training script of the graph names no cutoff")
    return size, widths, list(type_map), float(rcut), float(rcut_smth)


def tf_apumd_model_data(model_file):
    """The dictionary of the PyTorch backends for a frozen TF-APUMD graph.

    The model comes in the float precision of the environment
    (``DP_INTERFACE_PREC``), as any PT model does; a TF graph holds its
    weights in float64 or float32 whichever it was trained with.

    Parameters
    ----------
    model_file : str
        The frozen graph (``.pb``).

    Returns
    -------
    dict
        What ``deepmd.pt.utils.serialization.serialize_from_file`` returns
        for a PT model, with the descriptor flag ``apumd_pad_slots`` set.
    """
    import torch

    from deepmd.pt.apumd.data.data import (
        jdata_deepmd_input,
    )
    from deepmd.pt.apumd.utils.config import (
        ApumdConfig,
    )
    from deepmd.pt.apumd.utils.guard import (
        APUMD_VERSION_COMBOS,
        check_apumd_block,
        finalize_apumd_model,
    )
    from deepmd.pt.model.model import (
        get_model,
    )
    from deepmd.pt.utils.env import (
        GLOBAL_PT_FLOAT_PRECISION,
        RESERVED_PRECISION_DICT,
    )

    constants = graph_constants(model_file)
    script = json.loads(_string(constants, "train_attr/training_script") or "{}")
    size, widths, type_map, rcut, rcut_smth = _contract(
        script, _string(constants, "model_attr/tmap")
    )
    if size not in APUMD_VERSION_COMBOS:
        raise ValueError(
            f"unsupported TF-APUMD graph: max_nnei {size[0]}, feature width "
            f"{size[1]}, fitting width {size[2]}; the PT contract holds "
            f"{sorted(APUMD_VERSION_COMBOS)}"
        )

    # The PT model script of the contract, derived as the training entry
    # derives it (deepmd.pt.apumd.entrypoints.train.normalized_input).
    block = deepcopy(dict(jdata_deepmd_input.get("apumd") or {}))
    seed = [int(v) for v in (block.get("seed") or [1, 1])]
    block.update(
        {
            "enable": True,
            "version": 1,
            "max_nnei": size[0],
            "fea_size": size[1],
            "net_size": size[2],
        }
    )
    check_apumd_block(block)
    config = ApumdConfig(block)
    config.init_from_deepmd_input(
        {
            "descriptor": {
                "seed": seed[0],
                "sel": size[0],
                "rcut": rcut,
                "rcut_smth": rcut_smth,
            },
            "fitting_net": {"seed": seed[1]},
            "type_map": type_map,
        }
    )
    config.init_train_mode("cnn")
    model_script = finalize_apumd_model(
        config.get_model_jdata(), max_nnei=size[0], type_map=type_map
    )
    activation = _fitting_activation(constants)
    model_script["fitting_net"]["activation_function"] = activation
    # The embedding nets keep the activation the graph evaluates (the PT
    # template of the contract is written with tanh).
    model_script["descriptor"]["activation_function"] = _descriptor_activation(
        model_file
    )
    model_script["descriptor"]["apumd_pad_slots"] = True
    # A PT network of this tree is float64 unless its script says otherwise;
    # the model is written in the precision of the environment.
    precision = RESERVED_PRECISION_DICT[GLOBAL_PT_FLOAT_PRECISION]
    model_script["descriptor"]["precision"] = precision
    model_script["fitting_net"]["precision"] = precision
    if widths != [size[1]] * 3:
        model_script["descriptor"]["neuron"] = list(widths)

    data = get_model(deepcopy(model_script)).serialize()
    descriptor = data["descriptor"]

    # --- statistics and type embedding
    variables = descriptor["@variables"]
    for key, name in (("davg", "t_avg"), ("dstd", "t_std")):
        variables[key] = _statistics(
            _float(constants, "descrpt_attr/" + name),
            np.shape(variables[key]),
            name,
        )
    embedding = descriptor["type_embedding"]["embedding"]["layers"][0]["@variables"]
    for key, name in (("w", "matrix_1"), ("b", "bias_1")):
        slot = np.shape(embedding[key])
        embedding[key] = (
            _place_rows(_float(constants, "type_embed_net/" + name), slot, name)
            if key == "w"
            else _place(_float(constants, "type_embed_net/" + name), slot, name)
        )

    # --- the geometric net and the two-side type-pair net
    for collection, suffix in (
        ("embeddings", ""),
        ("embeddings_strip", "_two_side_ebd"),
    ):
        layers = descriptor[collection]["networks"][0]["layers"]
        if len(layers) != len(widths):
            raise ValueError(f"the PT descriptor holds {len(layers)} embedding layers")
        for index, layer in enumerate(layers):
            for key, kind in (("w", "matrix"), ("b", "bias")):
                name = f"filter_type_all/{kind}_{index + 1}{suffix}"
                layer["@variables"][key] = _place(
                    _float(constants, name),
                    np.shape(layer["@variables"][key]),
                    name,
                )

    # --- the fitting net; the type-embedding branch sits behind the first layer
    fitting = data["fitting"]
    layers = fitting["nets"]["networks"][0]["layers"]
    first = layers[0]["@variables"]
    branch = _float(constants, "layer_0/tweight")
    stacked = np.concatenate(
        [
            _first_layer_matrix(
                constants, int(np.shape(first["w"])[0]) - int(branch.shape[0])
            ),
            branch,
        ],
        axis=0,
    )
    first["w"] = _place(stacked, np.shape(first["w"]), "layer_0/[matrix|tweight]")
    first["b"] = _place(
        _float(constants, "layer_0/bias"), np.shape(first["b"]), "layer_0/bias"
    )
    for index in range(1, len(layers)):
        layer = layers[index]["@variables"]
        stem = "final_layer" if index == len(layers) - 1 else f"layer_{index}"
        if layer.get("idt") is not None:
            raise ValueError("the PT fitting net expects no resnet timestep")
        for key, kind in (("w", "matrix"), ("b", "bias")):
            name = f"{stem}/{kind}"
            layer[key] = _place(_float(constants, name), np.shape(layer[key]), name)
    fitting["@variables"]["bias_atom_e"] = _place(
        _float(constants, "fitting_attr/t_bias_atom_e"),
        np.shape(fitting["@variables"]["bias_atom_e"]),
        "fitting_attr/t_bias_atom_e",
    )
    # A graph frozen before the output transform existed carries neither
    # node; zeros and ones are what the transform then amounts to.
    for key, name, fill in (
        ("out_bias", "t_out_bias", 0.0),
        ("out_std", "t_out_std", 1.0),
    ):
        slot = data["@variables"][key]
        node = "model_attr/model_attr/" + name
        data["@variables"][key] = (
            _place(_float(constants, node), np.shape(slot), node)
            if node in constants
            else np.full(np.shape(slot), fill)
        )

    # The networks take the tensors of the dictionary as they are
    # (NetworkCollection.deserialize replaces their weights), so the arrays
    # carry the precision of the environment themselves.
    data = _cast(data, np.dtype(str(GLOBAL_PT_FLOAT_PRECISION).split(".")[-1]).name)
    output = {
        "backend": "PyTorch",
        "pt_version": str(torch.__version__),
        "model": data,
        "model_def_script": model_script,
        # TF evaluates a dense neighbor list.
        "lower_input_kind": "nlist",
        "@variables": {},
    }
    for node in ("model_attr/min_nbor_dist", "train_attr/min_nbor_dist"):
        if node in constants:
            output["@variables"]["min_nbor_dist"] = _scalar(constants, node)
            break
    log.info(
        "tf2pt: %s -> PT %s: types %s, contract max_nnei %d / width %d / "
        "fitting %d, descriptor net %s, cutoff %.3f / %.3f, embedding %s, "
        "fitting %s, empty neighbor slots on",
        os.path.basename(model_file),
        precision,
        type_map,
        size[0],
        size[1],
        size[2],
        widths,
        rcut,
        rcut_smth,
        model_script["descriptor"]["activation_function"],
        activation,
    )
    return output
