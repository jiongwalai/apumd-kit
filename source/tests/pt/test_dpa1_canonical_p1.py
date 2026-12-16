# SPDX-License-Identifier: LGPL-3.0-or-later
"""P1 canonical DPA1 fused epilogue tests (fixed-point force fold + single op).

Builds one synthetic compact-canonical graph with a plausible quintic table
and checks, entirely at the torch.ops level (no model artifacts needed):

* the fixed-point fold (``dpa1_canonical_force_virial``) matches the legacy
  chain (``dpa1_canonical_compress_backward`` + ``canonical_edge_force_virial``
  over a source CSR) for force and frame virial, and matches an fp64
  index_add reference of the same edge gradients;
* the fold's per-atom and frame virials match the legacy source-attributed
  gather chain;
* fold outputs are bitwise reproducible across repeated runs;
* an out-of-range cotangent NaNs the whole frame (forces, atom virial,
  frame virial) through the guard word;
* the single fused operator (``dpa1_canonical_energy_force``) reproduces the
  four-operator chain (compress -> energy_gradient -> fold) for energy,
  atom energy, force and virial, and tiling is equivalent to one run.
"""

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


def _load_ops() -> bool:
    if not (torch.cuda.is_available() and os.path.isfile(DEFAULT_KERNELS_LIB)):
        return False
    torch.ops.load_library(DEFAULT_KERNELS_LIB)
    # dpa1_canonical_compress is registered by the master op_pt library; the
    # standalone kernels library only adds the small-system CUDA kernels, so
    # make sure the PyTorch backend ops are loaded before probing the schemas.
    import deepmd.pt  # noqa: F401

    return (
        hasattr(torch.ops.deepmd, "dpa1_canonical_force_virial")
        and hasattr(torch.ops.deepmd, "dpa1_canonical_energy_force")
        and hasattr(torch.ops.deepmd, "dpa1_canonical_compress")
    )


class CanonicalCase:
    """One synthetic compact canonical system shared by the test methods."""

    def __init__(self, device: torch.device) -> None:
        torch.manual_seed(20261201)
        rng = np.random.default_rng(20261201)
        self.device = device
        self.ntypes = 4
        self.width = 32
        self.axis = 4
        self.rcut = 6.0
        self.rcut_smooth = 0.5
        self.lower = 0.5
        self.upper = 5.5
        self.stride0 = 0.002
        self.stride1 = 0.025
        self.table_max = 6.5
        self.nnei = 120.0

        n_side = 5
        positions = []
        types = []
        idx = 0
        for ix in range(n_side):
            for iy in range(n_side):
                for iz in range(n_side):
                    positions.append(np.array([ix, iy, iz], dtype=np.float64) * 1.9)
                    types.append(idx % self.ntypes)
                    idx += 1
        pos = np.array(positions)
        pos += rng.uniform(-0.05, 0.05, pos.shape)
        self.natoms = len(pos)

        src_list = []
        dst_list = []
        vec_list = []
        for dst in range(self.natoms):
            for src in range(self.natoms):
                if src == dst:
                    continue
                vec = pos[src] - pos[dst]
                if np.linalg.norm(vec) < self.rcut:
                    src_list.append(src)
                    dst_list.append(dst)
                    vec_list.append(vec)
        self.nedges = len(src_list)
        storage = max(self.nedges, 2)

        order = np.argsort(dst_list, kind="stable")
        src_sorted = np.array(src_list)[order]
        vec_sorted = np.array(vec_list)[order]
        row_counts = np.bincount(
            np.array(dst_list)[order], minlength=self.natoms
        ).astype(np.int64)
        self.destination_row_ptr = torch.tensor(
            np.concatenate([[0], np.cumsum(row_counts)]),
            dtype=torch.int64,
            device=device,
        )
        self.source = torch.zeros(storage, dtype=torch.uint32, device=device)
        self.source[: self.nedges] = torch.tensor(src_sorted, device=device).to(
            torch.uint32
        )
        self.edge_vec = torch.zeros(storage, 3, dtype=torch.float32, device=device)
        self.edge_vec[: self.nedges] = torch.tensor(
            vec_sorted, dtype=torch.float32, device=device
        )
        self.atype = torch.tensor(types, dtype=torch.int64, device=device)
        self.n_node = torch.tensor([self.natoms], dtype=torch.int64, device=device)

        edge_index = torch.zeros(2, storage, dtype=torch.int64, device=device)
        edge_index[0, : self.nedges] = self.source[: self.nedges].long()
        edge_index[1, : self.nedges] = torch.repeat_interleave(
            torch.arange(self.natoms, device=device),
            self.destination_row_ptr[1:] - self.destination_row_ptr[:-1],
        )
        _destination_order, _dst_ptr, self.source_order, self.source_row_ptr = (
            torch.ops.deepmd.build_graph_csr(edge_index, self.natoms, self.nedges)
        )
        self.source_order = self.source_order.to(torch.uint32).contiguous()
        self.source_row_ptr = self.source_row_ptr.contiguous()

        segments = (
            int((self.upper - self.lower) / self.stride0)
            + int((self.table_max - self.upper) / self.stride1)
            + 2
        )
        table = rng.uniform(-0.02, 0.02, (segments, self.width * 6))
        self.table = torch.tensor(table, dtype=torch.float32, device=device)
        self.gate_table = torch.tensor(
            rng.uniform(-0.5, 0.5, (self.ntypes * self.ntypes, self.width)),
            dtype=torch.float32,
            device=device,
        )
        self.type_embedding = torch.randn(self.ntypes + 1, 8, device=device) * 0.1
        self.mean = torch.zeros(self.ntypes + 1, 4, device=device)
        self.inverse_stddev = torch.ones(self.ntypes + 1, 4, device=device)
        self.degree_gain = torch.empty(0, device=device)

        # The random coefficients leave the quadratic descriptor at ~1e-8, so
        # the cotangent is scaled into a regime with O(1e-3) eV/A forces.
        self.dgrad_scale = 2.0e6

    def descriptor_and_moment(self, type_mode=0):
        descriptor, _rotation, moment = torch.ops.deepmd.dpa1_canonical_compress(
            self.edge_vec,
            self.source,
            self.destination_row_ptr,
            self.atype,
            self.type_embedding,
            self.mean,
            self.inverse_stddev,
            self.degree_gain,
            self.table,
            self.gate_table,
            type_mode,
            0,  # concatenate_type_embedding
            0,  # write_rotation
            1,  # smooth
            self.axis,
            self.lower,
            self.upper,
            self.table_max,
            self.stride0,
            self.stride1,
            self.rcut,
            self.rcut_smooth,
            1e-8,
            self.nnei,
            4,
        )
        return descriptor, moment

    def fold(self, dgrad, want_atom_virial=True, type_mode=0, moment=None):
        return torch.ops.deepmd.dpa1_canonical_force_virial(
            dgrad,
            self.moment if moment is None else moment,
            self.edge_vec,
            self.source,
            self.destination_row_ptr,
            self.atype,
            self.mean,
            self.inverse_stddev,
            self.degree_gain,
            self.table,
            self.gate_table,
            type_mode,
            1,
            self.axis,
            self.lower,
            self.upper,
            self.table_max,
            self.stride0,
            self.stride1,
            self.rcut,
            self.rcut_smooth,
            1e-8,
            self.nnei,
            self.n_node,
            want_atom_virial,
        )

    def legacy_chain(self, dgrad):
        edge_grad = torch.ops.deepmd.dpa1_canonical_compress_backward(
            dgrad,
            None,
            self.moment,
            self.edge_vec,
            self.source,
            self.destination_row_ptr,
            self.atype,
            self.mean,
            self.inverse_stddev,
            self.degree_gain,
            self.table,
            self.gate_table,
            0,
            1,
            self.axis,
            self.lower,
            self.upper,
            self.table_max,
            self.stride0,
            self.stride1,
            self.rcut,
            self.rcut_smooth,
            1e-8,
            self.nnei,
        )
        return torch.ops.deepmd.canonical_edge_force_virial(
            edge_grad,
            self.edge_vec,
            self.destination_row_ptr,
            self.source_row_ptr,
            self.source_order,
            self.n_node,
            self.edge_vec.new_empty(0),
            self.natoms,
            True,
        )


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestCanonicalFoldP1(unittest.TestCase):
    """dpa1_canonical_force_virial: parity, determinism, guard."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.case = CanonicalCase(torch.device("cuda"))
        descriptor, moment = cls.case.descriptor_and_moment()
        cls.case.moment = moment
        cls.dgrad = (
            torch.rand(descriptor.shape, device=descriptor.device)
            * 0.01
            * cls.case.dgrad_scale
        )

    def test_fold_matches_legacy_and_fp64(self) -> None:
        case = self.case
        force_ref, atom_vir_ref, virial_ref, _ = case.legacy_chain(self.dgrad)
        force, virial, atom_virial = case.fold(self.dgrad)
        torch.cuda.synchronize()

        dforce = (force - force_ref.to(torch.float64)).abs().max().item()
        self.assertLess(dforce, 1e-6, "force parity vs legacy chain")
        dvir = (
            (virial - virial_ref.reshape(virial.shape).to(torch.float64))
            .abs()
            .max()
            .item()
        )
        self.assertLess(dvir, 1e-5, "frame virial parity vs legacy chain")

        edge_grad = torch.ops.deepmd.dpa1_canonical_compress_backward(
            self.dgrad,
            None,
            case.moment,
            case.edge_vec,
            case.source,
            case.destination_row_ptr,
            case.atype,
            case.mean,
            case.inverse_stddev,
            case.degree_gain,
            case.table,
            case.gate_table,
            0,
            1,
            case.axis,
            case.lower,
            case.upper,
            case.table_max,
            case.stride0,
            case.stride1,
            case.rcut,
            case.rcut_smooth,
            1e-8,
            case.nnei,
        )
        g = edge_grad[: case.nedges].to(torch.float64)
        dst = torch.repeat_interleave(
            torch.arange(case.natoms, device=case.device),
            case.destination_row_ptr[1:] - case.destination_row_ptr[:-1],
        )
        reference = torch.zeros(case.natoms, 3, dtype=torch.float64, device=case.device)
        reference.index_add_(0, dst, g)
        reference.index_add_(0, case.source[: case.nedges].long(), -g)
        exact = (force - reference).abs().max().item()
        self.assertLess(exact, 1e-7, "fixed-point vs fp64 index_add")

        frame_dst = atom_virial.sum(0)
        frame_src = atom_vir_ref.reshape(atom_virial.shape).to(torch.float64).sum(0)
        attribution_gap = (frame_dst - frame_src).abs().max().item()
        self.assertLess(attribution_gap, 1e-5)
        atom_gap = (
            (atom_virial - atom_vir_ref.reshape(atom_virial.shape).to(torch.float64))
            .abs()
            .max()
            .item()
        )
        self.assertLess(atom_gap, 1e-7, "per-atom virial attribution parity")

    def test_fold_is_bitwise_reproducible(self) -> None:
        force_a, virial_a, atom_a = self.case.fold(self.dgrad)
        force_b, virial_b, atom_b = self.case.fold(self.dgrad)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(force_a, force_b))
        self.assertTrue(torch.equal(virial_a, virial_b))
        self.assertTrue(torch.equal(atom_a, atom_b))

    def test_out_of_range_cotangent_marks_the_whole_frame(self) -> None:
        force, virial, atom_virial = self.case.fold(self.dgrad * 1e14)
        torch.cuda.synchronize()
        self.assertTrue(
            torch.isnan(force).all(), "guarded frame forces must be all NaN"
        )
        self.assertTrue(torch.isnan(virial).all())
        self.assertTrue(torch.isnan(atom_virial).all())

    def test_apumd_forward_and_backward_match_reference(self) -> None:
        from deepmd.kernels.cuda.dpa1.graph_compress import (
            _cpu_forward,
        )

        case = self.case
        storage = case.edge_vec.shape[0]
        physical = int(case.destination_row_ptr[-1])
        edge_index = torch.zeros(
            2, storage, dtype=torch.int64, device=case.edge_vec.device
        )
        edge_index[0, :physical] = case.source[:physical].to(torch.int64)
        edge_index[1, :physical] = torch.repeat_interleave(
            torch.arange(case.natoms, device=case.edge_vec.device),
            case.destination_row_ptr[1:] - case.destination_row_ptr[:-1],
        )
        edge_mask = torch.zeros(storage, dtype=torch.bool, device=case.edge_vec.device)
        edge_mask[:physical] = True
        destination_order = torch.arange(
            storage, dtype=torch.int64, device=case.edge_vec.device
        )
        edge_vec_ref = case.edge_vec.detach().clone().requires_grad_(True)
        descriptor_ref, _rotation_ref, moment_ref = _cpu_forward(
            edge_vec_ref,
            edge_index,
            edge_mask,
            destination_order,
            case.destination_row_ptr,
            case.atype,
            case.type_embedding,
            case.mean,
            case.inverse_stddev,
            case.degree_gain,
            case.table,
            case.gate_table,
            2,
            0,
            0,
            1,
            case.axis,
            False,
            case.lower,
            case.upper,
            case.table_max,
            case.stride0,
            case.stride1,
            case.rcut,
            case.rcut_smooth,
            1e-8,
            case.nnei,
            4,
        )
        descriptor, moment = case.descriptor_and_moment(2)
        torch.testing.assert_close(descriptor, descriptor_ref, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(moment, moment_ref, atol=5e-4, rtol=2e-3)

        apumd_dgrad = self.dgrad * 1e-3
        edge_gradient_ref = torch.autograd.grad(
            descriptor_ref,
            edge_vec_ref,
            grad_outputs=apumd_dgrad,
        )[0]
        edge_gradient = torch.ops.deepmd.dpa1_canonical_compress_backward(
            apumd_dgrad,
            None,
            moment,
            case.edge_vec,
            case.source,
            case.destination_row_ptr,
            case.atype,
            case.mean,
            case.inverse_stddev,
            case.degree_gain,
            case.table,
            case.gate_table,
            2,
            1,
            case.axis,
            case.lower,
            case.upper,
            case.table_max,
            case.stride0,
            case.stride1,
            case.rcut,
            case.rcut_smooth,
            1e-8,
            case.nnei,
        )
        torch.testing.assert_close(
            edge_gradient[:physical],
            edge_gradient_ref[:physical],
            atol=2e-5,
            rtol=2e-4,
        )


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestCanonicalSingleOpP1(unittest.TestCase):
    """dpa1_canonical_energy_force: chain parity and tile equivalence."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.case = CanonicalCase(torch.device("cuda"))
        descriptor, moment = cls.case.descriptor_and_moment()
        cls.case.moment = moment
        # A small fitting network over the 128-wide descriptor.
        width_in = descriptor.shape[1]
        cls.ws = [
            torch.randn(width_in, 16, device=descriptor.device) * 0.05,
            torch.randn(16, 16, device=descriptor.device) * 0.05,
        ]
        cls.bs = [
            torch.zeros(16, device=descriptor.device),
            torch.zeros(16, device=descriptor.device),
        ]
        cls.resnets = [0, 0]
        cls.w_head = torch.randn(16, device=descriptor.device) * 0.05
        cls.b_head = torch.zeros(1, device=descriptor.device)
        cls.bias_atom_e = torch.randn(
            cls.case.ntypes + 1, dtype=torch.float64, device=descriptor.device
        )
        cls.seed = torch.ones(
            cls.case.natoms, dtype=torch.float64, device=descriptor.device
        )

    def _single(self, tile, want_atom_virial=True, type_mode=0, act=0):
        case = self.case
        return torch.ops.deepmd.dpa1_canonical_energy_force(
            case.edge_vec,
            case.source,
            case.destination_row_ptr,
            case.atype,
            case.type_embedding,
            case.mean,
            case.inverse_stddev,
            case.degree_gain,
            case.table,
            case.gate_table,
            type_mode,
            0,  # concatenate_type_embedding
            1,  # smooth
            case.axis,
            case.lower,
            case.upper,
            case.table_max,
            case.stride0,
            case.stride1,
            case.rcut,
            case.rcut_smooth,
            1e-8,
            case.nnei,
            4,  # basis_dim
            self.ws,
            self.bs,
            self.resnets,
            self.w_head,
            self.b_head,
            self.bias_atom_e,
            act,
            self.seed,
            case.n_node,
            tile,
            want_atom_virial,
            [],  # fitting-route table: the dispatch rules decide (P2.1)
        )

    def _chain(self, type_mode=0, act=0):
        from deepmd.kernels.cuda.graph_fitting import (
            _cpu_backward,
            _cpu_forward,
        )

        case = self.case
        descriptor, moment = case.descriptor_and_moment(type_mode)
        # CPU fitting reference in fp32 on the GPU tensors.
        e_raw, saved = _cpu_forward(
            descriptor,
            case.atype,
            self.ws,
            self.bs,
            self.resnets,
            self.w_head,
            self.b_head,
            self.bias_atom_e,
            act,
        )
        cotangent = _cpu_backward(
            self.seed.reshape(-1, 1),
            saved,
            self.ws,
            self.bs,
            self.resnets,
            self.w_head,
            act,
        )
        atom_energy = e_raw * self.seed.reshape(-1, 1)
        energy = atom_energy.sum(0, keepdim=True)
        force, virial, atom_virial = case.fold(
            cotangent.to(torch.float32), type_mode=type_mode, moment=moment
        )
        return energy, atom_energy, force, virial, atom_virial

    def test_single_op_matches_chain(self) -> None:
        energy, atom_energy, force, virial, atom_virial = self._single(0)
        (
            energy_ref,
            atom_energy_ref,
            force_ref,
            virial_ref,
            atom_virial_ref,
        ) = self._chain()
        torch.cuda.synchronize()
        # The chain reference evaluates the fitting with torch matmul while
        # the operator uses pedantic cuBLAS GEMMs; both are fp32 roundings of
        # the same arithmetic, so the differences stay at the fp32 level.
        self.assertLess(
            (energy - energy_ref).abs().max().item(),
            5e-6,
            "frame energy parity",
        )
        self.assertLess(
            (atom_energy - atom_energy_ref).abs().max().item(),
            5e-6,
            "atom energy parity",
        )
        self.assertLess((force - force_ref).abs().max().item(), 1e-5, "force parity")
        self.assertLess((virial - virial_ref).abs().max().item(), 1e-4, "virial parity")

    def test_tiling_is_equivalent(self) -> None:
        whole = self._single(0)
        tiled = self._single(19)  # deliberately not a divisor of natoms
        torch.cuda.synchronize()
        # The fixed-point fold is exact, but the fitting GEMMs round
        # differently at different run lengths, so tiling is compared at
        # the fp32 level rather than bitwise.
        for a, b in zip(whole, tiled, strict=False):
            if a.numel():
                self.assertLess(
                    (a - b).abs().max().item(),
                    5e-6 * max(1.0, b.abs().max().item()),
                    "tiling must not change any output beyond fp32 rounding",
                )

    def test_apumd_tanh4_single_op_matches_chain(self) -> None:
        actual = self._single(0, type_mode=2, act=2)
        reference = self._chain(type_mode=2, act=2)
        torch.cuda.synchronize()
        for got, want in zip(actual, reference, strict=False):
            if got.numel():
                torch.testing.assert_close(
                    got,
                    want,
                    atol=2e-5 * max(1.0, float(want.abs().max())),
                    rtol=2e-5,
                )


if __name__ == "__main__":
    unittest.main()
