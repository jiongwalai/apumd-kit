# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD descriptor settings must be opt-in across backends."""

import io
from typing import (
    Any,
)

import pytest
import torch

from deepmd.pt.model.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.pt.model.descriptor.se_a import (
    DescrptSeA,
)
from deepmd.pt.model.descriptor.se_atten_v2 import (
    DescrptSeAttenV2,
)
from deepmd.utils.argcheck import (
    normalize,
)


def _normalize_descriptor(kind: str, backend: str, **flags: bool) -> dict[str, Any]:
    data = {
        "model": {
            "type_map": ["H", "O"],
            "descriptor": {"type": kind, "sel": 8, "attn_layer": 0, **flags},
            "fitting_net": {},
        },
        "training": {"numb_steps": 1, "training_data": {"systems": ["."]}},
    }
    options = normalize(data, backend=backend)["model"]["descriptor"]
    options.pop("type")
    return options


@pytest.mark.parametrize("backend", ["pt", "pd", "pt_expt"])
@pytest.mark.parametrize("kind", ["se_atten", "dpa1", "se_atten_v2"])
def test_standard_attention_schema(kind: str, backend: str) -> None:
    """Normalizing ordinary input must preserve the backend constructor API."""
    options = _normalize_descriptor(kind, backend)
    assert "apumd_enable" not in options
    assert "apumd_two_side_strip" not in options
    if backend == "pt":
        cls = DescrptSeAttenV2 if kind == "se_atten_v2" else DescrptDPA1
        with torch.device("meta"):
            block = cls(ntypes=2, **options).se_atten
        assert block._apumd_gr2d_idx.device == block.mean.device
        assert not block._apumd_enable


def test_explicit_apumd_descriptor_settings() -> None:
    """Both persisted switches survive strict normalization and rebuild."""
    options = _normalize_descriptor(
        "se_atten", "pt", apumd_enable=True, apumd_two_side_strip=True
    )
    options["tebd_input_mode"] = "strip"
    options["type_one_side"] = True
    with torch.device("meta"):
        block = DescrptDPA1(ntypes=2, **options).se_atten
    assert block._apumd_enable
    assert block._apumd_force_two_side_strip
    assert block.tebd_dim_input == 2 * block.tebd_dim
    assert block._apumd_gr2d_idx.device == block.mean.device
    assert block._apumd_gr2d_idx.numel() == block.axis_neuron * block.filter_neuron[-1]


def test_ordinary_se_a_torchscript_roundtrip() -> None:
    """Ordinary SeA must not compile the Python-only APUMD table helpers."""
    descriptor = DescrptSeA(
        rcut=6.0, rcut_smth=0.5, sel=[1], neuron=[4, 8], axis_neuron=4, seed=1
    ).cpu()
    buffer = io.BytesIO()
    torch.jit.save(torch.jit.script(descriptor), buffer)
    buffer.seek(0)
    restored = torch.jit.load(buffer, map_location="cpu")
    coord = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.2, 0.0]], dtype=torch.float64)
    atype = torch.tensor([[0, 0]])
    nlist = torch.tensor([[[1], [0]]])
    torch.testing.assert_close(
        restored(coord, atype, nlist), descriptor(coord, atype, nlist)
    )
