# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared setup for the APUMD PT tests."""

import pytest


@pytest.fixture(autouse=True)
def _isolate_apumd(apumd_runtime) -> None:
    """Use the same fixture as the APUMD modules in the parent directory."""
