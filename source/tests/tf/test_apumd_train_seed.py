# SPDX-License-Identifier: LGPL-3.0-or-later
import importlib

import pytest

from deepmd.tf.env import (
    tf,
)


@pytest.mark.parametrize("seed", [None, 0, 123])
def test_apumd_graph_seed(monkeypatch, tmp_path, seed):
    """Honor an explicit seed and discard graph state even on training errors."""
    entry = importlib.import_module("deepmd.tf.apumd.entrypoints.train")
    monkeypatch.chdir(tmp_path)
    training = {} if seed is None else {"seed": seed}
    monkeypatch.setattr(entry, "normalized_input", lambda *_: {"training": training})
    monkeypatch.setattr(entry.FioDic, "save", lambda *_: None)
    monkeypatch.setattr(entry.apumd_cfg, "save", lambda *_: None)
    observed = []

    def stop_after_setup(**kwargs):
        observed.append(tf.get_default_graph().seed)
        raise RuntimeError("stop at training")

    monkeypatch.setattr(entry, "train", stop_after_setup)
    tf.reset_default_graph()
    with pytest.raises(RuntimeError, match="stop at training"):
        entry.train_apumd(INPUT="input.json", init_model=None, restart=None)
    assert observed == [seed]
    assert tf.get_default_graph().seed is None
