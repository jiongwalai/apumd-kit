# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check APUMD configuration reuse across successive training inputs."""

from deepmd.tf.apumd.utils.config import (
    ApumdConfig,
)


def test_missing_section_disables_previous_apumd_model() -> None:
    """An input without APUMD must not inherit the previous trainer's mode."""
    cfg = ApumdConfig({})
    cfg.enable = True
    cfg.init_from_jdata({})
    assert not cfg.enable
