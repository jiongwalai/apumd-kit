# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for the size and values of PairTab spline lookups."""

import unittest

import numpy as np

from deepmd.dpmodel.atomic_model.pairtab_atomic_model import (
    PairTabAtomicModel,
)


class TestPairTabSplineExtraction(unittest.TestCase):
    def test_matches_per_pair_reference(self) -> None:
        """Clip negative indices and keep the last segment at the upper bound."""
        rng = np.random.default_rng(42)
        nspline = 7
        i_type = rng.integers(0, 3, size=(2, 4))
        j_type = rng.integers(0, 3, size=(2, 4, 6))
        idx = np.broadcast_to(
            [-1.5, 0, 3.5, nspline - 1, nspline, nspline + 1], j_type.shape
        )
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                table = rng.standard_normal((3, 3, nspline, 4)).astype(dtype)
                expected = np.zeros((*idx.shape, 4), dtype=dtype)
                for f, i, j in np.ndindex(idx.shape):
                    segment = idx[f, i, j]
                    if segment <= nspline:
                        k = int(min(max(segment, 0), nspline - 1))
                        expected[f, i, j] = table[i_type[f, i], j_type[f, i, j], k]
                result = PairTabAtomicModel._extract_spline_coefficient(
                    i_type, j_type, idx, table, np.int64(nspline)
                )
                self.assertEqual(result.dtype, table.dtype)
                np.testing.assert_array_equal(result, expected)

    def test_singleton_and_empty_neighbor_axes(self) -> None:
        """Preserve frame, local atom and neighbor axes through masking."""
        table = np.ones((1, 1, 3, 4))
        for shape in ((1, 1, 1), (2, 1, 3), (1, 3, 0)):
            with self.subTest(shape=shape):
                result = PairTabAtomicModel._extract_spline_coefficient(
                    np.zeros(shape[:2], dtype=np.int64),
                    np.zeros(shape, dtype=np.int64),
                    np.full(shape, 4.0),
                    table,
                    np.int64(3),
                )
                np.testing.assert_array_equal(result, np.zeros((*shape, 4)))

    def test_lookup_does_not_expand_all_segments(self) -> None:
        """Detect per-pair expansion without risking an out-of-memory test."""
        reads = []

        class TrackedTable(np.ndarray):
            def __getitem__(self, key: object) -> np.ndarray:
                result = super().__getitem__(key)
                if not np.shares_memory(result, self):
                    reads.append(result.size)
                return result

        table = np.ones((2, 2, 256, 4)).view(TrackedTable)
        shape = (2, 8, 16)
        result = PairTabAtomicModel._extract_spline_coefficient(
            np.zeros(shape[:2], dtype=np.int64),
            np.ones(shape, dtype=np.int64),
            np.full(shape, 5.0),
            table,
            np.int64(256),
        )
        np.testing.assert_array_equal(result, np.ones((*shape, 4)))
        self.assertTrue(reads)
        self.assertLessEqual(max(reads), result.size)
