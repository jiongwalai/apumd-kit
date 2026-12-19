# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest
import torch


@pytest.fixture(scope="package", autouse=True)
def clear_cuda_memory(request):
    yield
    torch.cuda.empty_cache()


@pytest.fixture
def apumd_runtime(monkeypatch: pytest.MonkeyPatch):
    """Keep APUMD tables and the CPU default local to an individual test."""
    from deepmd.pt.apumd.utils.config import (
        ApumdConfig,
        apumd_cfg,
    )

    # All modules hold the same object, including those imported at collection.
    monkeypatch.setattr(apumd_cfg, "__dict__", ApumdConfig({}).__dict__)
    with torch.device("cpu"):
        yield
