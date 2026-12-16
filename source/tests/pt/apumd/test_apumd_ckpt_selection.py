# SPDX-License-Identifier: LGPL-3.0-or-later
"""Checkpoint selection for the APUMD export chain.

``freeze``, ``weight``, ``mapt`` and ``wrap`` must all agree on one checkpoint.
The selection must follow the training step, not the file mtime: ``save_dir`` /
EMA copies and restored files can be touched after a later step was written.
"""

from __future__ import annotations

import os
from typing import (
    TYPE_CHECKING,
)

import pytest

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

pytest.importorskip("torch")

from deepmd.pt.apumd.entrypoints.train import (
    _latest_ckpt_file,
)


def _touch(path: Path, mtime: float) -> Path:
    path.write_bytes(b"x")
    os.utime(path, (mtime, mtime))
    return path


def test_highest_step_wins_over_newest_mtime(tmp_path):
    prefix = tmp_path / "model.ckpt"
    _touch(tmp_path / "model.ckpt-100.pt", 1000.0)
    newest = _touch(tmp_path / "model.ckpt-200.pt", 2000.0)
    # a stale copy that was written last must not win
    _touch(tmp_path / "model.ckpt-150.pt", 3000.0)

    assert _latest_ckpt_file(str(prefix)) == str(newest)


def test_ema_copy_is_not_preferred_over_a_live_step(tmp_path):
    """The EMA copy is a separate prefix; it must not shadow the live weights."""
    prefix = tmp_path / "model.ckpt"
    live = _touch(tmp_path / "model.ckpt-300.pt", 1000.0)
    _touch(tmp_path / "model.ckpt.ema-300.pt", 5000.0)

    assert _latest_ckpt_file(str(prefix)) == str(live)


def test_no_checkpoint_returns_none(tmp_path):
    assert _latest_ckpt_file(str(tmp_path / "absent")) is None


def test_step_less_names_fall_back_to_mtime(tmp_path):
    prefix = tmp_path / "model.ckpt"
    _touch(tmp_path / "model.ckpt.bak.pt", 1000.0)
    newer = _touch(tmp_path / "model.ckpt.tmp.pt", 2000.0)

    assert _latest_ckpt_file(str(prefix)) == str(newer)
