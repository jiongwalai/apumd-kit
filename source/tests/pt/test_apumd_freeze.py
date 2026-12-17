# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest

from deepmd.pt.apumd.entrypoints.freeze import (
    convert_pt_name_to_apumd,
    save_weight_pt,
)

pytestmark = pytest.mark.usefixtures("apumd_runtime")


def test_convert_mapping_basic():
    assert convert_pt_name_to_apumd("xxx.bias_atom_e") == "fitting_attr.t_bias_atom_e"
    assert convert_pt_name_to_apumd("descriptor.mean") == "descrpt_attr.t_avg"
    assert convert_pt_name_to_apumd("descriptor.stddev") == "descrpt_attr.t_std"
    assert (
        convert_pt_name_to_apumd("type_embedding.embedding_net.layers.0.matrix")
        == "type_embed_net.matrix_1"
    )
    assert (
        convert_pt_name_to_apumd("descriptor.filter_layers.networks.2.layers.1.bias")
        == "filter_type_all.bias_2_2"
    )
    assert (
        convert_pt_name_to_apumd("fitting.filter_layers.networks.0.layers.0.matrix")
        == "layer_0.matrix"
    )
    assert (
        convert_pt_name_to_apumd("fitting.filter_layers.networks.1.layers.0.matrix")
        == "layer_0_type_1.matrix"
    )
    assert (
        convert_pt_name_to_apumd("fitting.filter_layers.networks.0.layers.3.bias")
        == "final_layer.bias"
    )


def test_save_weight_min_dist_and_alias(tmp_path):
    import torch
    from collections import OrderedDict

    class Dummy:
        min_nbor_dist = 1.234

        def state_dict(self):
            return OrderedDict(
                {
                    "descriptor.filter_layers.networks.0.layers.0.matrix": torch.ones(
                        1, 1
                    ),
                    "xxx.bias_atom_e": torch.zeros(2),
                }
            )

    out = tmp_path / "weight.npy"
    dic = save_weight_pt(Dummy(), str(out))
    assert dic["train_attr.min_nbor_dist"] == 1.234
    assert "filter_type_all.matrix_1_0" in dic
    assert "filter_type_all.matrix_1" in dic
    assert "t_bias_atom_e" in dic
