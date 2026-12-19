# SPDX-License-Identifier: LGPL-3.0-or-later
import logging

log = logging.getLogger(__name__)


def get_weight(weights, key):
    if key in weights.keys():
        return weights[key]
    if key + "_1" in weights.keys():
        return weights[key + "_1"]
    return None


def get_normalize(weights: dict):
    avg = get_weight(weights, "descrpt_attr.t_avg")
    std = get_weight(weights, "descrpt_attr.t_std")
    return avg, std


def get_type_embedding_weight(weights: dict, layer_l: int):
    weight = get_weight(weights, f"type_embed_net.matrix_{layer_l}")
    bias = get_weight(weights, f"type_embed_net.bias_{layer_l}")
    idt = get_weight(weights, f"type_embed_net.idt_{layer_l}")
    return weight, bias, idt


def get_filter_weight(weights: dict, spe_j: int, layer_l: int):
    weight = get_weight(weights, f"filter_type_all.matrix_{layer_l}")
    bias = get_weight(weights, f"filter_type_all.bias_{layer_l}")
    idt = get_weight(weights, f"filter_type_all.idt_{layer_l}")
    return weight, bias, idt


def get_filter_type_weight(weights: dict, layer_l: int):
    weight = get_weight(weights, f"filter_type_all.matrix_{layer_l}_two_side_ebd")
    bias = get_weight(weights, f"filter_type_all.bias_{layer_l}_two_side_ebd")
    idt = get_weight(weights, f"filter_type_all.idt_{layer_l}_two_side_ebd")
    return weight, bias, idt


def get_fitnet_weight(weights: dict, spe_i: int, layer_l: int, nlayer: int = 10):
    if layer_l == nlayer - 1:
        weight = get_weight(weights, "final_layer.matrix")
        bias = get_weight(weights, "final_layer.bias")
        idt = get_weight(weights, "final_layer.idt")
    else:
        weight = get_weight(weights, f"layer_{layer_l}.matrix")
        bias = get_weight(weights, f"layer_{layer_l}.bias")
        idt = get_weight(weights, f"layer_{layer_l}.idt")
    return weight, bias, idt


def get_type_weight(weights: dict, layer_l: int):
    return get_weight(weights, f"layer_{layer_l}.tweight")
