#!/usr/bin/env python3

# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np

from deepmd.tf.env import (
    tf,
)
from deepmd.tf.apumd.utils.fio import (
    FioDic,
)
from deepmd.tf.utils.graph import (
    get_tensor_by_name_from_graph,
)


def filter_tensorVariableList(tensorVariableList) -> dict:
    r"""Get the name of variable for APUMD.

    | :code:`train_attr/min_nbor_dist`
    | :code:`descrpt_attr/t_avg:0`
    | :code:`descrpt_attr/t_std:0`
    | :code:`type_embed_net/matrix_{layer l}:0`
    | :code:`type_embed_net/bias_{layer l}:0`

    version 0:
    | :code:`filter_type_{atom i}/matrix_{layer l}_{atomj}:0`
    | :code:`filter_type_{atom i}/bias_{layer l}_{atomj}:0`
    | :code:`layer_{layer l}_type_{atom i}/matrix:0`
    | :code:`layer_{layer l}_type_{atom i}/bias:0`
    | :code:`final_layer_type_{atom i}/matrix:0`
    | :code:`final_layer_type_{atom i}/bias:0`

    version 1:
    | :code:`filter_type_all/matrix_{layer l}:0`
    | :code:`filter_type_all/bias_{layer l}:0`
    | :code:`filter_type_all/matrix_{layer l}_two_side_ebd:0`
    | :code:`filter_type_all/bias_{layer l}_two_side_ebd:0`
    | :code:`layer_{layer l}/matrix:0`
    | :code:`layer_{layer l}/bias:0`
    | :code:`final_layer/matrix:0`
    | :code:`final_layer/bias:0`

    fparam:
    | :code:`layer_0/fweight:0`
    | :code:`fitting_attr/t_fparam_avg:0`
    | :code:`fitting_attr/t_fparam_istd:0`
    """
    nameList = [tv.name for tv in tensorVariableList]
    nameList = [name.replace(":0", "") for name in nameList]
    nameList = [name.replace("/", ".") for name in nameList]

    dic_name_tv = {}
    for ii in range(len(nameList)):
        name = nameList[ii]
        tv = tensorVariableList[ii]
        p1 = name.startswith("descrpt_attr")
        p1 = p1 or name.startswith("fitting_attr")
        p1 = p1 or name.startswith("type_embed_net")
        p1 = p1 or name.startswith("filter_type_")
        p1 = p1 or name.startswith("layer_")
        p1 = p1 or name.startswith("final_layer")
        p1 = p1 or name.endswith("t_bias_atom_e")
        p2 = "Adam" not in name
        p3 = "XXX" not in name
        if p1 and p2 and p3:
            dic_name_tv[name] = tv
    return dic_name_tv


def save_weight(sess, file_name: str = "apumd/weight.npy") -> None:
    r"""Save the dictionary of weight to a npy file."""
    tvs = tf.global_variables()
    dic_key_tv = filter_tensorVariableList(tvs)
    dic_key_value = {}
    for key in dic_key_tv.keys():
        value = sess.run(dic_key_tv[key])
        dic_key_value[key] = value
    namelist = [n.name for n in tf.get_default_graph().as_graph_def().node]
    if "train_attr/min_nbor_dist" in namelist:
        min_dist = get_tensor_by_name_from_graph(
            tf.get_default_graph(), "train_attr/min_nbor_dist"
        )
    else:
        min_dist = 0.0
    dic_key_value["train_attr.min_nbor_dist"] = min_dist
    # The device and the QNN fitting initializer consume one per-type offset.
    # EnerModel builds its output variables under a second model_attr scope.
    bias = np.asarray(dic_key_value["fitting_attr.t_bias_atom_e"]).reshape(-1)
    model_bias = None
    for tv in tvs:
        name = tv.name.split(":")[0]
        if name in ("model_attr/t_out_std", "model_attr/model_attr/t_out_std"):
            if not np.all(sess.run(tv) == 1):
                raise ValueError("APUMD export requires unit model output scaling")
        elif name in ("model_attr/t_out_bias", "model_attr/model_attr/t_out_bias"):
            if model_bias is not None:
                raise ValueError("Multiple APUMD model output biases")
            model_bias = np.asarray(sess.run(tv)).reshape(bias.shape)
    if model_bias is not None:
        bias = bias + model_bias
    dic_key_value["fitting_attr.t_bias_atom_e"] = bias
    dic_key_value["t_bias_atom_e"] = bias
    FioDic().save(file_name, dic_key_value)
