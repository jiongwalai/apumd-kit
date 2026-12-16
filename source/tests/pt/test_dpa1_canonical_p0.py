# SPDX-License-Identifier: LGPL-3.0-or-later
"""P0 canonical DPA1 CUDA operator registration and numerical parity tests."""

import os
import unittest

import numpy as np
import torch


def _default_kernels_lib() -> str:
    """Path of the standalone kernel library installed next to the PyTorch ops.

    ``DP_KERNELS_CUDA_LIB`` overrides it, e.g. when the library is not
    installed into the package directory.
    """
    try:
        from deepmd.env import SHARED_LIB_DIR

        return str(SHARED_LIB_DIR / "libdeepmd_kernels_cuda.so")
    except Exception:
        return ""


DEFAULT_KERNELS_LIB = os.environ.get("DP_KERNELS_CUDA_LIB", _default_kernels_lib())

EXPECTED_DPA1_OPS = (
    "deepmd::dpa1_canonical_compress",
    "deepmd::dpa1_canonical_compress_backward",
    "deepmd::canonical_edge_force_virial",
    "deepmd::dpa1_graph_compress",
    "deepmd::dpa1_graph_compress_backward",
    "deepmd::dpa1_graph_descriptor",
    "deepmd::dpa1_graph_descriptor_backward",
    "deepmd::dpa1_graph_energy_force",
    "deepmd::graph_fitting",
    "deepmd::graph_fitting_backward",
    "deepmd::graph_fitting_energy_gradient",
)


class TestDPA1CanonicalP0(unittest.TestCase):
    """Verify ported DPA1 canonical CUDA ops load and register cleanly."""

    @unittest.skipUnless(
        torch.cuda.is_available() and os.path.isfile(DEFAULT_KERNELS_LIB),
        "Requires CUDA GPU and compiled libdeepmd_kernels_cuda.so",
    )
    def test_ported_cuda_ops_registered(self) -> None:
        torch.ops.load_library(DEFAULT_KERNELS_LIB)
        # The graph/descriptor/fitting schemas live in the master op_pt
        # library; the standalone kernels library only adds the small-system
        # CUDA kernels, so load the PyTorch backend ops before probing.

        registered = set(torch._C._dispatch_get_all_op_names())
        missing = [op for op in EXPECTED_DPA1_OPS if op not in registered]
        self.assertEqual(missing, [], f"Missing ported CUDA ops: {missing}")

    @unittest.skipUnless(
        os.path.isfile(os.environ.get("DP_P0_REF_NPZ", "")),
        "Set DP_P0_REF_NPZ to the DPA1 reference outputs to run this comparison",
    )
    def test_canonical_vs_l2_and_uncompressed_parity(self) -> None:
        ref_path = os.environ["DP_P0_REF_NPZ"]
        ref = np.load(ref_path)
        # Canonical vs L2 graph (both compressed fp32) should match closely
        np.testing.assert_allclose(ref["e_canon"], ref["e_l2"], rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(ref["f_canon"], ref["f_l2"], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(ref["v_canon"], ref["v_l2"], rtol=1e-4, atol=1e-4)
        # Canonical compressed vs uncompressed reference (quintic tabulation tolerance)
        np.testing.assert_allclose(
            ref["e_canon"], ref["e_uncomp"], rtol=1e-4, atol=1e-3
        )
        f_rmse = float(np.sqrt(np.mean((ref["f_canon"] - ref["f_uncomp"]) ** 2)))
        self.assertLess(f_rmse, 1e-3)


if __name__ == "__main__":
    unittest.main()
