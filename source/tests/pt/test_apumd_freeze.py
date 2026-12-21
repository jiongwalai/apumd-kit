# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest
import torch
import numpy as np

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


@pytest.mark.parametrize("numb_fparam", [0, 1, 2])
def test_standalone_checkpoint_weight_uses_canonical_layout(tmp_path, numb_fparam):
    from deepmd.pt.apumd.utils.config import (
        apumd_cfg,
    )
    from deepmd.pt.apumd.utils.fio import (
        FioDic,
    )
    from deepmd.pt.apumd.utils.pack import (
        wrap_fparam,
    )
    from deepmd.pt.entrypoints.main import (
        export_apumd_weight_from_checkpoint,
    )

    checkpoint = tmp_path / "model.ckpt-1.pt"
    output = tmp_path / "weight.npy"
    model_params = {
        "descriptor": {
            "type": "se_atten",
            "sel": 128,
            "neuron": [8, 16, 32],
            "axis_neuron": 4,
            "attn_layer": 0,
            "type_one_side": True,
            "activation_function": "tanh",
            "rcut": 7.0,
            "rcut_smth": 0.5,
        },
        "fitting_net": {
            "neuron": [128, 128, 128],
            "numb_fparam": numb_fparam,
            "activation_function": "tanh4",
            "resnet_dt": False,
        },
        "type_map": ["Ag", "I"],
    }
    matrix = torch.arange((136 + numb_fparam) * 128, dtype=torch.float64).reshape(
        -1, 128
    )
    fitting = "model.Default.atomic_model.fitting_net"
    state = {
        "_extra_state": {"model_params": model_params},
        "model.Default.atomic_model.descriptor.se_atten.mean": torch.ones(2, 128, 4),
        "model.Default.atomic_model.descriptor.se_atten.stddev": torch.ones(2, 128, 4),
        "model.Default.min_nbor_dist": torch.tensor(0.42),
        f"{fitting}.filter_layers.networks.0.layers.0.matrix": matrix,
    }
    if numb_fparam:
        state[f"{fitting}.fparam_avg"] = torch.tensor([0.25, -0.25][:numb_fparam])
        state[f"{fitting}.fparam_inv_std"] = torch.tensor([2.0, 0.5][:numb_fparam])
    torch.save({"model": state}, checkpoint)

    export_apumd_weight_from_checkpoint(str(checkpoint), str(output))

    packed = np.load(output, allow_pickle=True)
    assert packed.shape == (1,)
    weights = FioDic().load(str(output))
    assert "descrpt_attr.t_avg" in weights
    assert weights["descrpt_attr.t_avg"].shape == (2, 512)
    assert "descrpt_attr.t_std" in weights
    assert weights["train_attr.min_nbor_dist"] == pytest.approx(0.42)
    assert not any(key.startswith("model.Default") for key in weights)
    assert apumd_cfg.fitn["numb_fparam"] == numb_fparam
    np.testing.assert_array_equal(weights["layer_0.matrix"], matrix[:128].numpy())
    np.testing.assert_array_equal(weights["layer_0.tweight"], matrix[128:136].numpy())
    if numb_fparam:
        np.testing.assert_array_equal(
            weights["fitting_attr.t_fparam_avg"], [0.25, -0.25][:numb_fparam]
        )
        np.testing.assert_array_equal(
            weights["fitting_attr.t_fparam_istd"], [2.0, 0.5][:numb_fparam]
        )
        np.testing.assert_array_equal(weights["layer_0.fweight"], matrix[136:].numpy())
    else:
        assert "layer_0.fweight" not in weights
    if numb_fparam == 2:
        # The checkpoint retains both statistics, but model.pb only has one pair.
        with pytest.raises(ValueError, match="shared frame parameter statistics"):
            wrap_fparam(numb_fparam, 128, weights)
    else:
        assert len(wrap_fparam(numb_fparam, 128, weights)) == 2 + numb_fparam * 128


def test_pt_expt_frame_weights_are_packable(tmp_path):
    from deepmd.pt.apumd.entrypoints.freeze import (
        apply_v1_tweight_compat,
        check_weight_keys,
    )
    from deepmd.pt.apumd.utils.config import (
        apumd_cfg,
    )
    from deepmd.pt.apumd.utils.pack import (
        wrap_fparam,
    )
    from deepmd.pt_expt.apumd.freeze import (
        save_weight_pt_expt,
    )

    apumd_cfg.init_config_by_version(1, 1)
    apumd_cfg.numb_fparam = 1
    matrix = torch.arange(137 * 128, dtype=torch.float64).reshape(137, 128)

    class Model:
        def state_dict(self):
            return {
                "atomic_model.fitting.fparam_avg": torch.tensor([0.25]),
                "atomic_model.fitting.fparam_inv_std": torch.tensor([2.0]),
                "atomic_model.fitting.nets._module_networks.0.layers.0.w": matrix,
            }

    weights = save_weight_pt_expt(Model(), str(tmp_path / "weight.npy"))
    # Running the adapter on an already split dictionary must leave it intact.
    apply_v1_tweight_compat(weights)
    np.testing.assert_array_equal(weights["layer_0.matrix"], matrix[:128].numpy())
    np.testing.assert_array_equal(weights["layer_0.tweight"], matrix[128:136].numpy())
    np.testing.assert_array_equal(weights["layer_0.fweight"], matrix[136:].numpy())
    np.testing.assert_array_equal(weights["fitting_attr.t_fparam_avg"], [0.25])
    np.testing.assert_array_equal(weights["fitting_attr.t_fparam_istd"], [2.0])
    assert len(wrap_fparam(1, 128, weights)) == 130
    del weights["layer_0.fweight"]
    assert "layer_0.fweight" in check_weight_keys(weights)


def test_apumd_index_does_not_block_vanilla_dpa1_finetune():
    from deepmd.pt.model.descriptor.se_atten import (
        DescrptBlockSeAtten,
    )

    kwargs = {
        "rcut": 6.0,
        "rcut_smth": 0.5,
        "sel": 8,
        "ntypes": 2,
        "neuron": [8, 8],
        "axis_neuron": 4,
        "tebd_input_mode": "strip",
        "attn_layer": 0,
    }
    source = DescrptBlockSeAtten(
        **kwargs,
        type_one_side=False,
        apumd_enable=False,
        apumd_two_side_strip=False,
    )
    target = DescrptBlockSeAtten(
        **kwargs,
        type_one_side=True,
        apumd_enable=True,
        apumd_two_side_strip=True,
    )

    assert "_apumd_gr2d_idx" not in target.state_dict()
    assert target._apumd_gr2d_idx.numel() == 32
    target.load_state_dict(source.state_dict(), strict=True)

    legacy_state = target.state_dict()
    legacy_state["_apumd_gr2d_idx"] = torch.zeros(1, dtype=torch.long)
    target.load_state_dict(legacy_state, strict=True)


def test_check_weight_keys_reports_missing():
    from deepmd.pt.apumd.entrypoints.freeze import (
        check_weight_keys,
        required_weight_keys,
    )

    expected = required_weight_keys()
    dic = dict.fromkeys(expected, 0)
    assert check_weight_keys(dic) == []

    dic.pop("final_layer.bias")
    assert check_weight_keys(dic) == ["final_layer.bias"]

    # the "_1" alias of the first fitting layer counts as present
    dic["final_layer.bias"] = 0
    dic.pop("layer_0.matrix")
    dic["layer_0.matrix_1"] = 0
    assert "layer_0.matrix" not in check_weight_keys(dic)


def test_required_weight_keys_resolve_symbolic_nlayer():
    """The raw templates carry ``len(neuron)``; key derivation must not crash."""
    from deepmd.pt.apumd.entrypoints.freeze import (
        _nlayer,
        required_weight_keys,
    )
    from deepmd.pt.apumd.utils.config import (
        apumd_cfg,
    )

    assert _nlayer("len(neuron)", [8, 16, 32]) == 3
    assert _nlayer("len(neuron)+1", [8, 16, 32]) == 4
    assert _nlayer(5, [8, 16, 32]) == 5

    # Simulate an export that runs before the config was built: the singleton
    # still holds the symbolic template values instead of the evaluated ints.
    saved = {
        "fea_neuron": apumd_cfg.dscp.get("neuron"),
        "fea_nlayer": apumd_cfg.dscp.get("nlayer_fea"),
        "fit_neuron": apumd_cfg.fitn.get("neuron"),
        "fit_nlayer": apumd_cfg.fitn.get("nlayer_fit"),
    }
    try:
        apumd_cfg.dscp["neuron"] = [8, 16, 32]
        apumd_cfg.dscp["nlayer_fea"] = "len(neuron)"
        apumd_cfg.fitn["neuron"] = [128, 128, 128]
        apumd_cfg.fitn["nlayer_fit"] = "len(neuron)+1"
        keys = required_weight_keys()
        final = convert_pt_name_to_apumd(
            "fitting.filter_layers.networks.0.layers.3.bias"
        )
    finally:
        apumd_cfg.dscp["neuron"] = saved["fea_neuron"]
        apumd_cfg.dscp["nlayer_fea"] = saved["fea_nlayer"]
        apumd_cfg.fitn["neuron"] = saved["fit_neuron"]
        apumd_cfg.fitn["nlayer_fit"] = saved["fit_nlayer"]

    assert "filter_type_all.matrix_3" in keys
    assert "filter_type_all.matrix_4" not in keys
    assert "layer_2.bias" in keys
    # the fitting-layer renamer resolves the same symbolic depth
    assert final == "final_layer.bias"
