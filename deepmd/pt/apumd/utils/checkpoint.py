# SPDX-License-Identifier: LGPL-3.0-or-later
"""Locate the checkpoint published by a PT or PT-Expt training run."""

import glob
import os
import re


def latest_checkpoint(prefix: str, *, legacy: bool = False) -> str | None:
    """Respect save_dir links even when the prefix has stale numbered files."""
    link = f"{prefix}.pt"
    if os.path.islink(link) and os.path.isfile(link):
        return os.path.realpath(link)
    escaped = glob.escape(prefix)
    steps = []
    for path in glob.iglob(escaped + "-*.pt"):
        step = path[len(prefix) + 1 : -3]
        if step.isdecimal() and os.path.isfile(path):
            steps.append((int(step), os.path.getmtime(path), path))
    if steps:
        return max(steps)[2]
    if os.path.isfile(link):
        return link
    if legacy:
        # Older PT runs can publish unnumbered, dotted names beside the prefix.
        copies = (
            path
            for path in glob.iglob(escaped + ".*.pt")
            if os.path.isfile(path)
            and not re.search(r"(?:^|[._-])ema(?:[._-]|$)", path[len(prefix) :], re.I)
        )
        return max(copies, key=os.path.getmtime, default=None)
    return None
