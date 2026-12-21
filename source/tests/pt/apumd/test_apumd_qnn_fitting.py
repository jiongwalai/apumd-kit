# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD initialization and the PT quantized fitting path."""

import numpy as np
import pytest
import torch

from deepmd.pt.apumd.entrypoints.train import (
    _dp_state_from_zbl,
    train_apumd,
)
from deepmd.pt.apumd.fit.ener import (
    apumd_fitting_forward,
    apply_qnn_restore_policy,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.model.network.network import (
    TypeEmbedNetConsistent,
)
from deepmd.pt.model.task.ener import (
    EnergyFittingNet,
)
from deepmd.pt.train.training import (
    Trainer,
)


@pytest.mark.parametrize("offset", [0.0, 0.5])
def test_zbl_export_preserves_total_dp_energy_bias(offset: float) -> None:
    """The table's bias must stay on the host and each DP offset counts once."""
    key = "model.Default.atomic_model."
    bias = torch.tensor([[[1.0], [-2.0]]])
    state = {
        key + "out_bias": bias,
        key + "models.0.out_bias": torch.full_like(bias, offset),
        key + "models.1.out_bias": torch.full_like(bias, 100.0),
    }
    exported = _dp_state_from_zbl(state)
    assert list(exported) == [key + "out_bias"]
    torch.testing.assert_close(exported[key + "out_bias"], bias + offset)


def test_restart_and_finetune_are_exclusive() -> None:
    """Fail before opening the input file or either checkpoint."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_apumd(
            INPUT="missing.json",
            init_model=None,
            restart="restart.pt",
            finetune="source.pt",
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        Trainer({}, None, restart_model="restart.pt", finetune_model="source.pt")


@pytest.mark.parametrize("use_bias", [False, True])
def test_type_embedding_restores_one_based_layers(use_bias: bool) -> None:
    apumd_cfg.enable = True
    apumd_cfg.version = 1
    apumd_cfg.weight = {
        "type_embed_net.matrix_1": np.full((2, 3), 1.0),
        "type_embed_net.bias_1": np.full(3, -1.0),
        "type_embed_net.matrix_2": np.full((3, 4), 2.0),
        "type_embed_net.bias_2": np.full(4, -2.0),
    }
    with apumd_cfg.model_build():
        embedding = TypeEmbedNetConsistent(
            ntypes=2, neuron=[3, 4], use_tebd_bias=use_bias
        )
    for index, layer in enumerate(embedding.embedding_net.layers, start=1):
        torch.testing.assert_close(layer.matrix, torch.full_like(layer.matrix, index))
        if use_bias:
            torch.testing.assert_close(layer.bias, torch.full_like(layer.bias, -index))
        else:
            assert layer.bias is None


@pytest.mark.parametrize("nf", [0, 1])
def test_qnn_fitting_matches_quantized_reference_and_gradients(nf: int) -> None:
    """QNN execution is local to the fitting net, including frame inputs."""
    apumd_cfg.enable = True
    apumd_cfg.version = 1
    apumd_cfg.init_train_mode("qnn")
    apumd_cfg.weight = {
        "layer_0.matrix": np.full((4, 6), 0.021),
        "layer_0.tweight": np.full((8, 6), -0.047),
        "layer_0.fweight": np.full((nf, 6), 0.031),
    }
    options = {
        "ntypes": 2,
        "dim_descrpt": 12,
        "neuron": [6, 6],
        "activation_function": "tanh4",
        "resnet_dt": False,
        "numb_fparam": nf,
        "precision": "float64",
        "seed": 12,
    }
    with apumd_cfg.model_build():
        qnn = EnergyFittingNet(**options)
    apply_qnn_restore_policy(torch.nn.Identity(), qnn)
    net = qnn.filter_layers.networks[0]
    matrix = net.layers[0].matrix
    torch.testing.assert_close(matrix[4:12], torch.full_like(matrix[4:12], -0.047))
    if nf:
        torch.testing.assert_close(matrix[12:], torch.full_like(matrix[12:], 0.031))
    cnn = EnergyFittingNet(**options)
    cnn.load_state_dict(qnn.state_dict())
    apumd_cfg.init_train_mode("cnn")
    x = torch.linspace(-0.7, 0.9, 48, dtype=matrix.dtype, device=matrix.device)
    x = x.reshape(2, 2, 12).requires_grad_()
    atype = torch.tensor([[0, 1], [1, 0]], device=x.device)
    frame = x.new_tensor([[0.1], [-0.2]]) if nf else None
    xx = x if frame is None else torch.cat([x, frame[:, None].expand(-1, 2, -1)], -1)
    result = qnn(x, atype, fparam=frame, return_atomic_feature=True)
    actual = result["energy"]
    expected = apumd_fitting_forward(
        net,
        xx,
        version=1,
        ntavc=8,
        quantize_fitting=True,
        nbit_data_fl=23,
        nbit_short_fl=19,
        numb_fparam=nf,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(net.call_last(result["atomic_feature"]), actual)
    dense = cnn(x, atype, fparam=frame)["energy"]
    assert not torch.equal(dense, actual)
    torch.testing.assert_close(
        torch.jit.script(cnn)(x, atype, fparam=frame)["energy"], dense
    )
    actual_grad = torch.autograd.grad(actual.sum(), (x, matrix))
    expected_grad = torch.autograd.grad(expected.sum(), (x, matrix))
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)
    for grad in actual_grad:
        assert torch.isfinite(grad).all()
        assert torch.count_nonzero(grad) > 0
