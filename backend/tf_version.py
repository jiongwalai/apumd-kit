# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read the TensorFlow version for both Python and CMake builds."""

from __future__ import annotations

import re
import sys
from functools import (
    lru_cache,
)
from pathlib import (
    Path,
)


@lru_cache
def get_tf_version(tf_path: str | Path | None) -> str:
    """Get TF version from a TF Python library path.

    Parameters
    ----------
    tf_path : str or Path
        TF Python library path

    Returns
    -------
    str
        version
    """
    if tf_path is None or tf_path == "":
        return ""
    version_file = (
        Path(tf_path) / "include" / "tensorflow" / "core" / "public" / "version.h"
    )
    major = minor = patch = None
    suffix = ""
    with version_file.open(encoding="utf-8") as f:
        for line in f:
            if line.startswith("#define TF_MAJOR_VERSION"):
                major = line.split()[-1]
            elif line.startswith("#define TF_MINOR_VERSION"):
                minor = line.split()[-1]
            elif line.startswith("#define TF_PATCH_VERSION"):
                patch = line.split()[-1]
            elif line.startswith("#define TF_VERSION_SUFFIX"):
                suffix = line.split()[-1].strip('"')
    if None in (major, minor, patch):
        # since TF 2.20.0, version information is no more contained in version.h
        # try to read version from tools/pip_package/setup.py
        # _VERSION = '2.20.0'
        setup_file = Path(tf_path) / "tools" / "pip_package" / "setup.py"
        if setup_file.exists():
            with setup_file.open(encoding="utf-8") as f:
                for line in f:
                    # parse with regex
                    match = re.search(
                        r"""^\s*_VERSION\s*=\s*['"](\d+)\.(\d+)\.(\d+)([a-zA-Z0-9]*)['"]""",
                        line,
                    )
                    if match:
                        major, minor, patch, suffix = match.groups()
                        break
    if None in (major, minor, patch):
        raise RuntimeError("Failed to read TF version")
    return ".".join((major, minor, patch)) + suffix


if __name__ == "__main__":
    sys.stdout.write(get_tf_version(sys.argv[1]))
