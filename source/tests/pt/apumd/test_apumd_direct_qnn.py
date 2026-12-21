# SPDX-License-Identifier: LGPL-3.0-or-later
"""Direct PT-Expt training must bind the same QNN as the staged command."""

import json
import shutil
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.pt.apumd.utils.config import (
    ApumdConfig,
    apumd_cfg,
)
from deepmd.pt_expt.apumd.entrypoints.train import (
    _normalized_input,
)
from deepmd.pt_expt.apumd.model import (
    build_model,
)
from deepmd.pt_expt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt_expt.train.wrapper import (
    ModelWrapper,
)
from deepmd.utils.argcheck import (
    normalize,
)
from deepmd.utils.compat import (
    update_deepmd_input,
)

_REF = Path(__file__).resolve().parent / "ref"


@pytest.fixture
def qnn_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.chdir(tmp_path)
    Path("apumd").mkdir()
    for name in ("config", "weight", "map"):
        shutil.copyfile(_REF / f"{name}_v1_cnn.npy", f"apumd/{name}.npy")
    user = json.loads((_REF / "train_cnn_v1.json").read_text(encoding="utf-8"))
    user["apumd"]["rcut"] = 7.0
    data = _REF.parents[4] / "examples" / "nvnmd" / "data"
    user["training"]["training_data"]["systems"] = [str(data)]
    qnn = _normalized_input(user, "input.json", qnn=True, qnn_numb_steps=1)
    return normalize(update_deepmd_input(qnn, warning=False))


@pytest.mark.parametrize("stale", [False, True])
def test_direct_qnn_uses_input_tables_and_fitting(
    qnn_input: dict, monkeypatch: pytest.MonkeyPatch, stale: bool
) -> None:
    """Compare both hooks with a staged model at identical weights."""
    reference = build_model(qnn_input["model"])
    wrapper = ModelWrapper(reference, model_params=qnn_input["model"])
    torch.save({"model": wrapper.state_dict()}, "init.pt")
    other = ApumdConfig({})
    if stale:
        other.enable = True
        other.quantize_descriptor = True
        other.map = {"unrelated": True}
    monkeypatch.setattr(apumd_cfg, "__dict__", other.__dict__)
    direct = get_trainer(qnn_input, init_model="init.pt").model
    assert apumd_cfg.map == ({"unrelated": True} if stale else {})
    descriptor = direct.atomic_model.descriptor
    assert descriptor.graph_lower_disabled.item()
    assert not any(p.requires_grad for p in descriptor.parameters())
    coord = torch.tensor(
        [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
    )
    atype = torch.tensor([[0, 1]])
    actual = direct(coord, atype)
    expected = reference(coord, atype)
    for key in ("energy", "force"):
        assert torch.isfinite(actual[key]).all()
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)


def test_direct_qnn_missing_map(qnn_input: dict) -> None:
    """A previous stage's valid in-memory map cannot mask a missing file."""
    assert apumd_cfg.map
    qnn_input["apumd"]["map_file"] = "missing.npy"
    with pytest.raises(ValueError, match=r"map_file.*missing\.npy"):
        get_trainer(qnn_input)
