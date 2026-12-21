# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check version detection without loading TensorFlow or its build tools."""

from __future__ import annotations

import subprocess
import sys
from pathlib import (
    Path,
)

import pytest


@pytest.mark.parametrize(
    ("suffix", "wheel_version", "expected"),
    [
        (None, None, "2.18.1"),
        ("-rc1", None, "2.18.1-rc1"),
        (None, "2.20.0", "2.20.0"),
        (None, "2.20.0rc1", "2.20.0rc1"),
    ],
)
def test_tensorflow_version_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str | None,
    wheel_version: str | None,
    expected: str,
) -> None:
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root))
    from backend.tf_version import (
        get_tf_version,
    )

    tf = tmp_path / "tensorflow"
    header = tf / "include" / "tensorflow" / "core" / "public" / "version.h"
    header.parent.mkdir(parents=True)
    lines = []
    if wheel_version is None:
        lines.extend(
            [
                "#define TF_MAJOR_VERSION 2",
                "#define TF_MINOR_VERSION 18",
                "#define TF_PATCH_VERSION 1",
            ]
        )
        if suffix is not None:
            lines.append(f'#define TF_VERSION_SUFFIX "{suffix}"')
    else:
        setup = tf / "tools" / "pip_package" / "setup.py"
        setup.parent.mkdir(parents=True)
        setup.write_text(f"_VERSION = '{wheel_version}'\n", encoding="utf-8")
    header.write_text("\n".join(lines), encoding="utf-8")

    assert get_tf_version(tf) == expected
    # CMake must also work without site packages or build-backend dependencies.
    result = subprocess.run(
        [sys.executable, "-S", str(root / "backend" / "tf_version.py"), str(tf)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == expected


def test_tensorflow_version_public_import(monkeypatch: pytest.MonkeyPatch) -> None:
    """The build backend and the standalone reader share the same cache."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from backend import (
        find_tensorflow,
        tf_version,
    )

    assert find_tensorflow.get_tf_version is tf_version.get_tf_version


def test_tensorflow_version_without_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from backend.tf_version import (
        get_tf_version,
    )

    header = tmp_path / "include" / "tensorflow" / "core" / "public" / "version.h"
    header.parent.mkdir(parents=True)
    header.touch()
    with pytest.raises(RuntimeError, match="Failed to read TF version"):
        get_tf_version(tmp_path)
