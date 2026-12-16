# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np
from numpy.testing import assert_allclose

from deepmd.tf.env import (
    op_module,
    tf,
)


def _spline_table(rmin, hh, nspline, ntypes):
    """Cubic-spline table of a smooth pair potential, in the layout of the op.

    The potential is exp(-r), scaled per type pair so that the types matter.
    The coefficients are the derivatives at the nodes, in lattice units.
    """
    tab = np.zeros((ntypes * ntypes, nspline, 4))
    rr = rmin + hh * np.arange(nspline)
    for ti in range(ntypes):
        for tj in range(ntypes):
            sc = 1.0 + 0.1 * (ti + 1) * (tj + 2)
            f0 = sc * np.exp(-rr)
            tab[ti * ntypes + tj, :, 3] = f0
            tab[ti * ntypes + tj, :, 2] = -f0 * hh
            tab[ti * ntypes + tj, :, 1] = f0 * hh**2 / 2
            tab[ti * ntypes + tj, :, 0] = -f0 * hh**3 / 6
    return tab.reshape(-1)


def _cum_sum(sel):
    return np.cumsum([0, *list(sel)])


def _make_neighbors(coords, atype, nloc, sel_a, sel_r):
    """Neighbor list in the layout of the op: per-type slots, a then r.

    The neighbors of a type are taken by distance, the closest ones in the
    slots of the descriptor and the next ones in the slots of the fitting.
    """
    nframes, nall, _ = coords.shape
    sec_a, sec_r = _cum_sum(sel_a), _cum_sum(sel_r)
    nnei = sec_a[-1] + sec_r[-1]
    nlist = -np.ones((nframes, nloc, nnei), dtype=np.int32)
    rij = np.zeros((nframes, nloc, nnei, 3))
    for ff in range(nframes):
        for ii in range(nloc):
            dist = np.linalg.norm(coords[ff, :nall] - coords[ff, ii], axis=-1)
            for tt in range(len(sel_a)):
                of_tt = [
                    jj
                    for jj in np.argsort(dist, kind="stable")
                    if jj != ii and atype[ff, jj] == tt
                ]
                for nslot, jj in enumerate(of_tt[: sel_a[tt] + sel_r[tt]]):
                    if nslot < sel_a[tt]:
                        # a neighbor
                        slot = sec_a[tt] + nslot
                    else:
                        # r neighbor
                        slot = sec_a[-1] + sec_r[tt] + nslot - sel_a[tt]
                    nlist[ff, ii, slot] = jj
                    rij[ff, ii, slot] = coords[ff, jj] - coords[ff, ii]
    return rij, nlist


class TestPairTabOp(tf.test.TestCase):
    """The PairTab op evaluates the same pair potential on the GPU and the CPU."""

    def setUp(self) -> None:
        if not tf.test.is_gpu_available(cuda_only=True):
            self.skipTest("no CUDA GPU")
        config = tf.ConfigProto()
        # a missing GPU kernel must fail, not fall back to the CPU
        config.allow_soft_placement = False
        self.config = config
        rng = np.random.default_rng(20261207)
        self.nframes, self.ntypes, self.nloc, self.nall = 2, 2, 6, 8
        self.sel_a, self.sel_r = [2, 1], [1, 0]
        self.rmin, self.hh, self.nspline = 0.5, 0.01, 500
        self.tab_info = np.array([self.rmin, self.hh, self.nspline, self.ntypes])
        self.tab_data = _spline_table(self.rmin, self.hh, self.nspline, self.ntypes)
        # the local atoms are sorted by type; the last two atoms are ghosts
        self.atype = np.tile(
            np.array([0, 0, 0, 0, 1, 1, 0, 1], dtype=np.int32), (self.nframes, 1)
        )
        self.natoms = np.array([self.nloc, self.nall, 4, 2], dtype=np.int32)
        coords = np.zeros((self.nframes, self.nall, 3))
        for ff in range(self.nframes):
            while True:
                # no pair below the lower boundary of the table
                x = rng.uniform(0.8, 6.0, size=(self.nall, 3))
                dist = np.linalg.norm(x[:, None] - x[None, :], axis=-1)
                np.fill_diagonal(dist, np.inf)
                if dist.min() > 0.8:
                    break
            coords[ff] = x
        self.scale = rng.uniform(0.5, 1.5, size=(self.nframes, self.nloc))
        self.rij, self.nlist = _make_neighbors(
            coords, self.atype, self.nloc, self.sel_a, self.sel_r
        )
        # every slot of the descriptor holds a neighbor
        nnei_a = sum(self.sel_a)
        self.assertGreaterEqual((self.nlist[:, :, :nnei_a] >= 0).mean(), 0.9)

    def _eval(self, device, dtype):
        with tf.device(device):
            tab_info = tf.constant(self.tab_info, dtype=tf.float64)
            tab_data = tf.constant(self.tab_data, dtype=tf.float64)
            atype = tf.constant(self.atype, dtype=tf.int32)
            # the op takes the neighbor slots flattened per frame
            rij = tf.constant(self.rij.reshape(self.nframes, -1), dtype=dtype)
            nlist = tf.constant(self.nlist.reshape(self.nframes, -1), dtype=tf.int32)
            natoms = tf.constant(self.natoms, dtype=tf.int32)
            scale = tf.constant(self.scale, dtype=dtype)
            ener, force, virial = op_module.pair_tab(
                tab_info,
                tab_data,
                atype,
                rij,
                nlist,
                natoms,
                scale,
                sel_a=self.sel_a,
                sel_r=self.sel_r,
            )
        with self.cached_session(config=self.config) as sess:
            return sess.run([ener, force, virial])

    def test_gpu_matches_cpu(self) -> None:
        for dtype, rtol, atol in ((tf.float64, 1e-10, 1e-12), (tf.float32, 1e-5, 1e-6)):
            ener_c, force_c, virial_c = self._eval("/CPU:0", dtype)
            ener_g, force_g, virial_g = self._eval("/GPU:0", dtype)
            # the result is not trivial
            self.assertGreater(np.abs(ener_c).max(), 1e-3)
            self.assertGreater(np.abs(force_c).max(), 1e-3)
            self.assertGreater(np.abs(virial_c).max(), 1e-4)
            assert_allclose(ener_g, ener_c, rtol=rtol, atol=atol)
            assert_allclose(force_g, force_c, rtol=rtol, atol=atol)
            assert_allclose(virial_g, virial_c, rtol=rtol, atol=atol)


if __name__ == "__main__":
    unittest.main()
