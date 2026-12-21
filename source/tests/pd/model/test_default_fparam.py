# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the Paddle fitting contract for optional frame parameters."""

import pytest

from deepmd.pd.model.task.ener import (
    EnergyFittingNet,
)


@pytest.mark.parametrize("default", [[], [0.0], [1.5]])
def test_reject_default_fparam(default: list[float]) -> None:
    """Reject unsupported defaults before constructing a network."""
    with pytest.raises(ValueError, match="default_fparam is not supported in Paddle"):
        EnergyFittingNet(
            ntypes=1,
            dim_descrpt=3,
            neuron=[4],
            numb_fparam=1,
            default_fparam=default,
        )


def test_read_default_fparam() -> None:
    """Accept missing and null defaults and reject a non-null fitting field."""
    fitting = EnergyFittingNet(ntypes=1, dim_descrpt=3, neuron=[4], numb_fparam=1)
    data = fitting.serialize()
    assert data["default_fparam"] is None
    assert EnergyFittingNet.deserialize(data).get_dim_fparam() == 1
    data["default_fparam"] = [1.5]
    with pytest.raises(ValueError, match="default_fparam is not supported in Paddle"):
        EnergyFittingNet.deserialize(data)
    data.pop("default_fparam")
    data["@version"] = 3
    assert EnergyFittingNet.deserialize(data).get_dim_fparam() == 1
