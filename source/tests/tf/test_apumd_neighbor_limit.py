# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD neighbor limits also apply without interactive Python helpers."""

import pytest

from deepmd.tf.apumd.utils.config import (
    ApumdConfig,
)


def test_reject_excess_neighbors_without_site(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ApumdConfig({})
    cfg.max_nnei = 128
    descriptor = {"sel": 129, "neuron": [8, 16, 32], "axis_neuron": 4}
    monkeypatch.delattr("builtins.exit", raising=False)
    with pytest.raises(SystemExit) as exc:
        cfg.init_dscp(descriptor)
    assert exc.value.code == 1
