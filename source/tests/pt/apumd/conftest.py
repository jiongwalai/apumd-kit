# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared setup for the APUMD PT tests.

``source/tests/pt/__init__.py`` deliberately pins the default device to an
invalid cuda ordinal so that the core model code cannot create a tensor without
saying where it lives.  The APUMD port does not thread a device through its
numpy-based config/mapt/wrap helpers, so these tests pin the default device to
cpu instead - the same thing ``test_apumd_training.py`` does at module level.
"""

import pytest
import torch


@pytest.fixture(autouse=True)
def apumd_default_device_cpu():
    try:
        previous = torch.get_default_device()
    except AttributeError:  # torch < 2.3
        previous = None
    torch.set_default_device("cpu")
    try:
        yield
    finally:
        if previous is not None:
            torch.set_default_device(previous)
