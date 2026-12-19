# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ordinary PT models must not inherit a previous APUMD training mode."""

from typing import (
    Any,
)

import pytest
import torch

from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.model.model import (
    get_model,
)


def _config(activation: str = "tanh") -> dict[str, Any]:
    return {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_atten",
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "sel": 8,
            "neuron": [4, 8],
            "axis_neuron": 4,
            "attn_layer": 0,
            "tebd_input_mode": "strip",
            "type_one_side": True,
            "seed": 1,
        },
        "fitting_net": {"neuron": [8, 8], "activation_function": activation, "seed": 2},
    }


@pytest.mark.parametrize("activation", ["tanh", "silu"])
def test_regular_model_after_apumd(
    activation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loaded QNN table must not change shapes, weights or activations."""
    monkeypatch.setattr(apumd_cfg, "enable", False)
    reference = get_model(_config(activation))
    monkeypatch.setattr(apumd_cfg, "enable", True)
    monkeypatch.setattr(apumd_cfg, "version", 1)
    monkeypatch.setattr(apumd_cfg, "quantize_descriptor", True)
    model = get_model(_config(activation))
    descriptor = model.get_descriptor().se_atten
    assert not descriptor._apumd_enable
    assert not descriptor._apumd_quantize_descriptor
    assert not descriptor._apumd_force_two_side_strip
    torch.testing.assert_close(model.state_dict(), reference.state_dict())


def test_apumd_build_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """Legacy training can opt in, and failed builds cannot leak that opt-in."""
    monkeypatch.setattr(apumd_cfg, "enable", True)
    monkeypatch.setattr(apumd_cfg, "version", 1)
    monkeypatch.setattr(apumd_cfg, "quantize_descriptor", True)
    with apumd_cfg.model_build():
        descriptor = get_model(_config()).get_descriptor().se_atten
        assert descriptor._apumd_enable
        assert descriptor._apumd_quantize_descriptor
        assert descriptor._apumd_force_two_side_strip
    with pytest.raises(ValueError, match="tanh4"), apumd_cfg.model_build():
        get_model(_config("silu"))
    config = _config("tanh4")
    config["descriptor"].update(apumd_enable=True, apumd_two_side_strip=True)
    rebuilt = get_model(config).get_descriptor().se_atten
    assert rebuilt._apumd_enable
    assert rebuilt._apumd_force_two_side_strip
    assert not rebuilt._apumd_quantize_descriptor
    assert not get_model(_config("silu")).get_descriptor().se_atten._apumd_enable


def test_pt_expt_quantization_is_local(monkeypatch: pytest.MonkeyPatch) -> None:
    """Installing a QNN hook must leave a second dense descriptor unchanged."""
    from deepmd.pt_expt.apumd import (
        descriptor as hooks,
    )
    from deepmd.pt_expt.apumd.model import (
        install_apumd_hooks,
    )
    from deepmd.pt_expt.descriptor.dpa1 import (
        DescrptDPA1,
    )

    options = _config()["descriptor"]
    options.pop("type")
    dense = DescrptDPA1(ntypes=2, **options)
    qnn = DescrptDPA1(ntypes=2, apumd_enable=True, apumd_two_side_strip=True, **options)
    coord = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    atype = torch.tensor([[0, 1]])
    nlist = torch.full((1, 2, 8), -1, dtype=torch.int64)
    nlist[0, :, 0] = torch.tensor([1, 0])
    reference = dense.call(coord, atype, nlist)[0]
    monkeypatch.setattr(apumd_cfg, "enable", True)
    monkeypatch.setattr(apumd_cfg, "quantize_descriptor", True)
    install_apumd_hooks(qnn)

    calls = []

    def check_qnn(descriptor: DescrptDPA1, *args: Any) -> Any:
        calls.append(descriptor)
        return (reference, None, None, None, None)

    monkeypatch.setattr(hooks, "quantize_forward", check_qnn)
    torch.testing.assert_close(dense.call(coord, atype, nlist)[0], reference)
    monkeypatch.setattr(apumd_cfg, "enable", False)
    qnn.call(coord, atype, nlist)
    assert calls == [qnn]
