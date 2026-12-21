# SPDX-License-Identifier: LGPL-3.0-or-later
"""A PT-Expt QNN must select the table path before batching and after load."""

import shutil
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
    patch,
)

import pytest
import torch

from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt_expt.apumd import (
    descriptor,
    model,
)
from deepmd.pt_expt.apumd.entrypoints import (
    train,
)
from deepmd.pt_expt.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.pt_expt.model.graph_lower import (
    model_uses_graph_lower,
)
from deepmd.pt_expt.train.training import (
    Trainer,
)

_REF = Path(__file__).resolve().parent / "ref"


def _check_batch_layout(config: dict, *, ragged: bool) -> None:
    """Inspect the real trainer's first batch decision, before stats or I/O."""

    class LayoutSelected(Exception):
        pass

    data = Mock()
    data.use_ragged_batches.side_effect = LayoutSelected
    with pytest.raises(LayoutSelected):
        Trainer(config, data)
    data.use_ragged_batches.assert_called_once_with(ragged)


def test_qnn_layout_and_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("apumd").mkdir()
    user = {
        "apumd": {
            "version": 1,
            "max_nnei": 128,
            "fea_size": 32,
            "net_size": 128,
            "type_map": ["Ge", "Te"],
            "rcut": 7.0,
            "rcut_smth": 0.5,
        },
        "training": {"training_data": {"batch_size": "mix:16"}},
    }
    cnn = train._normalized_input(user, "input.json", qnn=False, qnn_numb_steps=0)
    # A zero-mean CNN is graph-eligible. The corresponding QNN must never be.
    cnn["model"]["descriptor"]["set_davg_zero"] = True
    _check_batch_layout(cnn, ragged=True)
    source = model.build_model(cnn["model"])
    assert model_uses_graph_lower(source)

    apumd_cfg.set_ntype(2)
    apumd_cfg.save("apumd/config.npy")
    for name in ("weight", "map"):
        shutil.copyfile(_REF / f"{name}_v1_cnn.npy", f"apumd/{name}.npy")
    qnn = train._normalized_input(cnn, "input.json", qnn=True, qnn_numb_steps=1)
    qnn["model"]["descriptor"]["set_davg_zero"] = True
    _check_batch_layout(qnn, ragged=False)
    target = model.build_model(qnn["model"])
    target.load_state_dict(source.state_dict())
    assert not model_uses_graph_lower(target)
    assert model_uses_graph_lower(source)
    desc = next(m for m in target.modules() if isinstance(m, DescrptDPA1))
    assert desc.graph_lower_disabled.item()
    atype = torch.tensor([[0, 1]])
    with pytest.raises(NotImplementedError, match="APUMD QNN"):
        desc.call_graph(None, atype)
    coord = torch.tensor(
        [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
    )
    with patch.object(
        descriptor, "quantize_forward", wraps=descriptor.quantize_forward
    ) as quantized:
        output = target(coord, atype)
    quantized.assert_called_once()
    for key in ("energy", "force"):
        assert torch.isfinite(output[key]).all()
