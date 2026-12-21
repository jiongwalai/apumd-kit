# SPDX-License-Identifier: LGPL-3.0-or-later
"""Second derivatives of PT QNN energies during force and virial training."""

from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.pt.apumd.entrypoints.train import (
    normalized_input,
    normalized_input_qnn,
)
from deepmd.pt.apumd.fit.ener import (
    apply_qnn_restore_policy,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.network import (
    flt_apumd,
)
from deepmd.pt.model.model import (
    get_model,
)
from deepmd.utils.argcheck import (
    normalize,
)
from deepmd.utils.compat import (
    update_deepmd_input,
)

REF = Path(__file__).resolve().parent / "ref"


def test_flt_truncates_without_detaching() -> None:
    """Both passes use APUMD precision, including the incoming derivative."""
    x = torch.tensor([1.25], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([0.123456789], dtype=x.dtype, requires_grad=True)
    (dx,) = torch.autograd.grad((flt_apumd(x) * w).sum(), x, create_graph=True)
    torch.testing.assert_close(dx, flt_apumd(w.detach()), rtol=0, atol=0)
    assert not torch.equal(dx, w)
    (dw,) = torch.autograd.grad(dx, w, grad_outputs=w.detach())
    torch.testing.assert_close(dw, dx, rtol=0, atol=0)


@pytest.mark.parametrize("output", ["force", "virial"])
def test_qnn_derivative_loss_trains_fitting_layers(
    tmp_path, monkeypatch, output
) -> None:
    """Each loss alone must reach every fitting matrix in a real GeTe QNN."""
    monkeypatch.chdir(tmp_path)
    config = normalized_input(str(REF / "train_cnn_v1.json"), ".", "config.npy")
    apumd_cfg.set_ntype(len(config["model"]["type_map"]))
    apumd_cfg.save("config.npy")
    config = normalized_input_qnn(
        config,
        ".",
        "config.npy",
        str(REF / "weight_v1_cnn.npy"),
        str(REF / "map_v1_cnn.npy"),
        qnn_policy={"qnn_numb_steps": 2},
    )
    config = normalize(update_deepmd_input(config, warning=False))
    with apumd_cfg.model_build():
        model = get_model(config["model"])
    fitting = model.atomic_model.fitting_net
    apply_qnn_restore_policy(model.atomic_model.descriptor, fitting)
    model.train()
    matrices = [layer.matrix for layer in fitting.filter_layers.networks[0].layers]
    coord = matrices[0].new_tensor(
        [[[0.0, 0.0, 0.0], [2.65, 0.03, 0.15], [0.03, 2.9, 0.12]]]
    )
    atype = torch.tensor([[0, 1, 0]], device=coord.device)
    loss = model(coord, atype)[output].square().mean()
    assert loss.requires_grad
    for grad in torch.autograd.grad(loss, matrices):
        assert torch.isfinite(grad).all()
        assert torch.count_nonzero(grad) > 0
