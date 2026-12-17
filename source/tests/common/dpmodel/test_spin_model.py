# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression coverage for attribute forwarding during spin model copies."""

from copy import (
    deepcopy,
)
from types import (
    SimpleNamespace,
)

from deepmd.dpmodel.model.spin_model import (
    SpinModel,
)
from deepmd.utils.spin import (
    Spin,
)


def test_deepcopy_restores_backbone() -> None:
    """Copy reconstruction probes attributes before restoring the backbone."""
    model = SpinModel(SimpleNamespace(type_map=["Fe"]), Spin([True], [0.1]))

    copied = deepcopy(model)
    assert copied.type_map == model.type_map
    copied.type_map.append("O")
    assert model.type_map == ["Fe"]
