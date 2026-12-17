# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compatibility of release fitting dictionaries with the PT schema."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from deepmd.dpmodel.fitting.ener_fitting import EnergyFittingNet as DPEnergy
from deepmd.pt.model.atomic_model.energy_atomic_model import DPEnergyAtomicModel
from deepmd.pt.model.descriptor.se_a import DescrptSeA
from deepmd.pt.model.task.ener import EnergyFittingNet as PTEnergy
from deepmd.pt.utils import env


def test_default_fparam_round_trip() -> None:
    fitting = PTEnergy(
        ntypes=1,
        dim_descrpt=3,
        neuron=[4],
        numb_fparam=2,
        default_fparam=[0.75, -2.0],
        precision="float64",
        seed=47,
    )
    data = fitting.serialize()
    assert data["@version"] == 4
    reference = DPEnergy.deserialize(data)
    restored = PTEnergy.deserialize(reference.serialize())
    assert restored.has_default_fparam()
    assert reference.has_default_fparam()
    x = np.ones((2, 3, 3), dtype=np.float64)
    atype = np.zeros((2, 3), dtype=np.int64)
    values = np.array([[0.75, -2.0], [0.75, -2.0]], dtype=np.float64)
    expected = reference(x, atype, fparam=values)["energy"]
    np.testing.assert_array_equal(reference(x, atype)["energy"], expected)
    actual = restored(
        torch.from_numpy(x).to(env.DEVICE), torch.from_numpy(atype).to(env.DEVICE)
    )["energy"]
    np.testing.assert_allclose(
        actual.detach().cpu().numpy(), expected, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("factory", [PTEnergy, DPEnergy])
def test_old_and_future_fitting_versions(factory) -> None:
    data = PTEnergy(ntypes=1, dim_descrpt=3, neuron=[4], seed=47).serialize()
    data.pop("default_fparam")
    data["@version"] = 3
    assert not factory.deserialize(data).has_default_fparam()
    data["@version"] = 5
    with pytest.raises(ValueError, match="not compatible"):
        factory.deserialize(data)


@pytest.mark.parametrize("missing_first", [True, False])
def test_default_fparam_stats(missing_first: bool) -> None:
    """Use each system's actual frame count and preserve explicit parameters."""
    descriptor = DescrptSeA(6.0, 5.0, [2])
    fitting = PTEnergy(
        ntypes=1,
        dim_descrpt=descriptor.get_dim_out(),
        neuron=[4],
        numb_fparam=2,
        default_fparam=[0.75, -2.0],
        precision="float64",
        seed=47,
    )
    model = DPEnergyAtomicModel(descriptor, fitting, type_map=["H"])
    explicit = torch.tensor([[1.5, 1.0]], device=env.DEVICE, dtype=torch.float64)
    samples = [
        {"atype": torch.zeros((2, 3), device=env.DEVICE, dtype=torch.int64)},
        {
            "atype": torch.zeros((1, 3), device=env.DEVICE, dtype=torch.int64),
            "fparam": explicit,
        },
    ]
    if not missing_first:
        samples.reverse()
    # Isolate the fitting input statistics from descriptor and output statistics.
    with (
        patch.object(descriptor, "compute_input_stats"),
        patch.object(model, "compute_or_load_out_stat"),
    ):
        model.compute_or_load_stat(lambda: samples)
    np.testing.assert_array_equal(fitting.fparam_avg.cpu().numpy(), [1.0, -1.0])
