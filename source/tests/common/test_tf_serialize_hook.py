# SPDX-License-Identifier: LGPL-3.0-or-later
"""TensorFlow-only installations can serialize ordinary frozen graphs."""

import sys
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)

import pytest

from deepmd.backend.tensorflow import (
    TensorFlowBackend,
)


def test_plain_graph_does_not_import_pytorch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an identified APUMD graph may enter the PyTorch converter."""
    graph = tmp_path / "model.pb"
    graph.write_bytes(b"\x0a\x09\x0a\x01x\x12\x04NoOp")
    monkeypatch.setitem(
        sys.modules,
        "deepmd.tf.utils.serialization",
        SimpleNamespace(serialize_from_file=lambda path: {"generic": path}),
    )
    monkeypatch.setitem(sys.modules, "deepmd.pt", None)
    monkeypatch.setitem(sys.modules, "deepmd.pt.apumd.entrypoints.tf2pt", None)

    assert TensorFlowBackend().serialize_hook(graph) == {"generic": graph}
