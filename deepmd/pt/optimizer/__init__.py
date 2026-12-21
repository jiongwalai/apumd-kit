# SPDX-License-Identifier: LGPL-3.0-or-later
from .adamuon import (
    AdaMuonOptimizer,
)
from .hybrid_muon import (
    HybridMuonOptimizer,
)
from .KFWrapper import (
    KFOptimizerWrapper,
)
from .LKF import (
    LKFOptimizer,
)


# Short aliases matching the ``optimizer.type`` tags used in the input script.
AdaMuon = AdaMuonOptimizer
HybridMuon = HybridMuonOptimizer

__all__ = [
    "AdaMuon",
    "AdaMuonOptimizer",
    "HybridMuon",
    "HybridMuonOptimizer",
    "KFOptimizerWrapper",
    "LKFOptimizer",
]
