# SPDX-License-Identifier: LGPL-3.0-or-later
"""P3 canonical DPA1 generality tests.

Builds synthetic compact-canonical graphs and checks, entirely at the
torch.ops level (no model artifacts needed):

* P3.8 -- the source-CSR placeholder must not serve its consumers: the fused
  chain never reads the source CSR, the dual-CSR legacy assembly does, and
  the python drivers refuse a placeholder instead of silently serving
  zeroed source halves;
* P3.9 -- the force-assembly route resolution rules of the python drivers
  (per-atom virial, placeholder mark, determinism, environment override);
* P3.10 -- an explicit canonical export refuses fp64 / resnet_dt models;
* axis/table-width limit guards and the python table-padding helpers.

The references are independent fp64 reimplementations of the kernel math
(the environment, the quintic table with its two strides and C1
extrapolation, the type-pair gate and the ``G^T G`` contraction), evaluated
in torch on the device, so the tests stay free of model artifacts and of the
deepmd python stack.

Tests of fork-only kernel extensions that the master-aligned delivery does
not carry (``axis_neuron`` above sixteen, non-bucket table widths evaluated
through zero padding at the next bucket, a square gate-table requirement
with extra type-embedding rows, the ``-1`` gate-row sentinel for excluded
type pairs, and the C++ CPU kernel library P3.4) were dropped together with
the extensions: the graph/descriptor/fitting operators are the unmodified
master op_pt operators, the standalone kernel library only adds the
small-system CUDA kernels, and the CPU fallback of the canonical operators
stays the python reference (as in the master-aligned fork of
:mod:`deepmd.kernels`).
"""

import os
import unittest
from typing import (
    ClassVar,
)

import numpy as np
import torch

from .test_dpa1_canonical_p1 import (
    CanonicalCase,
    _load_ops,
)


def _switch(radius: torch.Tensor, rcut_smooth: float, rcut: float):
    u = ((radius - rcut_smooth) / (rcut - rcut_smooth)).clamp(0.0, 1.0)
    return u**3 * (-6 * u**2 + 15 * u - 10) + 1.0


def _reference_moments(
    case,
    table: torch.Tensor,
    gate_table: torch.Tensor,
    ntypes: int,
    edge_vec: torch.Tensor | None = None,
    exclude_pairs: set | None = None,
) -> torch.Tensor:
    """fp64 reference of the moment tensor ``(N, basis, W)`` of the case.

    Follows the kernel arithmetic: the environment of each destination-major
    edge, the quintic table lookup with two strides and C1 extrapolation, the
    type-pair gate and the neighbour-normalised accumulation.
    """
    device = case.edge_vec.device
    lower, upper, table_max = case.lower, case.upper, case.table_max
    stride0, stride1 = case.stride0, case.stride1
    protection = getattr(case, "protection", 1e-8)
    node_count = case.atype.numel()
    physical = int(case.destination_row_ptr[-1])
    width = table.shape[1] // 6
    segments = table.shape[0]
    first_stride = int((upper - lower) / stride0)

    moments = torch.zeros(node_count, 4, width, dtype=torch.float64, device=device)
    table64 = table.to(torch.float64)
    gate64 = gate_table.to(torch.float64)
    for node in range(node_count):
        begin = int(case.destination_row_ptr[node])
        end = int(case.destination_row_ptr[node + 1])
        if begin == end:
            continue
        vec = (case.edge_vec if edge_vec is None else edge_vec)[begin:end].to(
            torch.float64
        )
        src = case.source[begin:end].to(torch.int64)
        center_type = int(case.atype[node])
        neighbor_type = case.atype[src].to(torch.int64)
        if exclude_pairs is not None:
            keep = torch.tensor(
                [
                    (center_type, int(neighbor)) not in exclude_pairs
                    for neighbor in neighbor_type.tolist()
                ],
                dtype=torch.bool,
                device=device,
            )
            if not bool(keep.all()):
                vec = vec[keep]
                neighbor_type = neighbor_type[keep]
                if vec.shape[0] == 0:
                    continue
        length = vec.norm(dim=-1)
        sw = _switch(length, case.rcut_smooth, case.rcut)
        q = length + protection
        avg = case.mean[center_type].to(torch.float64)
        istd = case.inverse_stddev[center_type].to(torch.float64)
        radial = (sw / q - avg[0]) * istd[0]
        scale = sw / (q * q)
        basis = (
            torch.stack(
                [
                    radial,
                    (vec[:, 0] * scale - avg[1]) * istd[1],
                    (vec[:, 1] * scale - avg[2]) * istd[2],
                    (vec[:, 2] * scale - avg[3]) * istd[3],
                ],
                dim=-1,
            )
            / case.nnei
        )
        # Table location, exactly as locate_table.
        index = torch.where(
            radial < lower,
            torch.zeros_like(radial, dtype=torch.int64),
            torch.where(
                radial < upper,
                ((radial - lower) / stride0).floor().to(torch.int64),
                first_stride + ((radial - upper) / stride1).floor().to(torch.int64),
            ),
        )
        index = index.clamp(0, segments - 1)
        boundary = float(np.nextafter(table_max, lower))
        high_index = first_stride + int((boundary - upper) / stride1)
        coordinate = torch.where(
            radial < lower,
            torch.zeros_like(radial),
            torch.where(
                radial < upper,
                radial - (index.to(torch.float64) * stride0 + lower),
                torch.where(
                    radial < table_max,
                    radial
                    - ((index.to(torch.float64) - first_stride) * stride1 + upper),
                    table_max - ((high_index - first_stride) * stride1 + upper),
                ),
            ),
        )
        extrapolation = torch.where(
            radial < lower,
            radial - lower,
            torch.where(
                radial >= table_max, radial - table_max, torch.zeros_like(radial)
            ),
        )
        coeff = table64[index]  # (edges, 6W)
        coeff = coeff.reshape(-1, width, 6)
        dx = coordinate[:, None]
        value = (
            coeff[:, :, 0]
            + (
                coeff[:, :, 1]
                + (
                    coeff[:, :, 2]
                    + (coeff[:, :, 3] + (coeff[:, :, 4] + coeff[:, :, 5] * dx) * dx)
                    * dx
                )
                * dx
            )
            * dx
        )
        derivative = (
            coeff[:, :, 1]
            + (
                2 * coeff[:, :, 2]
                + (
                    3 * coeff[:, :, 3]
                    + (4 * coeff[:, :, 4] + 5 * coeff[:, :, 5] * dx) * dx
                )
                * dx
            )
            * dx
        )
        value = value + derivative * extrapolation[:, None]
        pair = center_type * ntypes + neighbor_type
        gate = gate64[pair]
        effective = gate * sw[:, None]  # the op runs smooth=1
        embedding = value * (1.0 + effective)
        moments[node] = (basis[:, :, None] * embedding[:, None, :]).sum(0)
    return moments


def _reference_descriptor(moments: torch.Tensor, axis: int) -> torch.Tensor:
    node_count, _, width = moments.shape
    gr_t = moments.permute(0, 2, 1)
    grrg = torch.matmul(gr_t, moments[:, :, :axis])
    return grrg.reshape(node_count, width * axis)


def _reference_edge_gradient(
    case, table, gate_table, ntypes, axis, dgrad, exclude_pairs=None
):
    """fp64 autograd reference of the backward: the edge gradients of
    ``sum(grrg * dgrad)`` through the reference moments.
    """
    device = case.edge_vec.device
    vec = case.edge_vec.clone().to(torch.float64).requires_grad_(True)
    moments = _reference_moments(
        case,
        table,
        gate_table,
        ntypes,
        edge_vec=vec,
        exclude_pairs=exclude_pairs,
    )
    grrg = _reference_descriptor(moments, axis)
    loss = (grrg * dgrad.to(torch.float64)).sum()
    (gradient,) = torch.autograd.grad(loss, vec)
    return gradient


def _forward_op(case, axis=None, table=None, gate_table=None, type_embedding=None):
    return torch.ops.deepmd.dpa1_canonical_compress(
        case.edge_vec,
        case.source,
        case.destination_row_ptr,
        case.atype,
        case.type_embedding if type_embedding is None else type_embedding,
        case.mean,
        case.inverse_stddev,
        case.degree_gain,
        case.table if table is None else table,
        case.gate_table if gate_table is None else gate_table,
        0,  # type_one_side
        0,  # concatenate_type_embedding
        0,  # write_rotation
        1,  # smooth
        case.axis if axis is None else axis,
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


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestAxisLimitsP3(unittest.TestCase):
    """P3.1: the C++ operator rejects an ``axis_neuron`` beyond the table width."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.case = CanonicalCase(torch.device("cuda"))

    def test_axis_beyond_the_table_width_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "axis"):
            _forward_op(self.case, axis=self.case.width + 1)


def _kernels_python_available() -> bool:
    try:
        import deepmd.kernels.cuda.dpa1.canonical
        import deepmd.kernels.cuda.dpa1.graph_compress  # noqa: F401
    except Exception:
        return False
    return True


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestSourceCsrPlaceholderP3(unittest.TestCase):
    """P3.8: the source-CSR placeholder must not serve its consumers.

    The fused chain never reads the source CSR, so its outputs -- the
    per-atom virial included -- cannot depend on it; the dual-CSR legacy
    assembly reads it, and the python drivers now refuse a placeholder
    instead of silently serving zeroed source halves.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.case = CanonicalCase(torch.device("cuda"))
        descriptor, moment = cls.case.descriptor_and_moment()
        cls.case.moment = moment
        generator = torch.Generator(device=descriptor.device)
        generator.manual_seed(20261211)
        cls.dgrad = (
            torch.rand(descriptor.shape, device=descriptor.device, generator=generator)
            * 0.01
            * cls.case.dgrad_scale
        )

    def test_legacy_and_fold_atom_virial_attribution_agree(self):
        # The fold's integer atomics attribute each edge term to its source
        # node, matching the dual-CSR legacy scatter without materializing a
        # per-edge virial tensor.
        case = self.case
        _force_ref, atom_vir_ref, _virial_ref, _ = case.legacy_chain(self.dgrad)
        _force, _virial, atom_virial = case.fold(self.dgrad)
        dst_values = atom_virial.cpu().numpy()
        src_values = atom_vir_ref.reshape(dst_values.shape).cpu().numpy()
        frame_gap = np.abs(dst_values.sum(0) - src_values.sum(0)).max()
        self.assertLess(frame_gap, 1e-5, "frame virial sums must agree")
        per_node_gap = np.abs(dst_values - src_values).max()
        self.assertLess(per_node_gap, 1e-7, "per-atom attribution must agree")

    @unittest.skipUnless(
        _kernels_python_available(), "requires the deepmd.kernels overlays"
    )
    def test_placeholder_graph_refuses_atomic_virial_and_legacy(self):
        from types import SimpleNamespace

        from deepmd.kernels.cuda.dpa1 import canonical

        graph = SimpleNamespace(source_csr_placeholder=True)
        with self.assertRaisesRegex(ValueError, "placeholder"):
            canonical.dpa1_canonical_compress_energy_force(
                None,
                None,
                graph,
                None,
                None,
                None,
                None,
                do_atomic_virial=True,
            )
        from unittest.mock import patch

        with (
            patch.object(canonical, "single_op_available", return_value=False),
            self.assertRaisesRegex(ValueError, "placeholder"),
        ):
            canonical.dpa1_canonical_compress_energy_force(
                None,
                None,
                graph,
                None,
                None,
                None,
                None,
                do_atomic_virial=False,
            )

    @unittest.skipUnless(
        _kernels_python_available(), "requires the deepmd.kernels overlays"
    )
    def test_dual_csr_chain_refuses_the_placeholder_flag(self):
        from deepmd.kernels.cuda.dpa1 import graph_compress

        saved = os.environ.get("DP_EXP_SKIP_SOURCE_CSR")
        os.environ["DP_EXP_SKIP_SOURCE_CSR"] = "1"
        try:
            with self.assertRaisesRegex(ValueError, "placeholder"):
                graph_compress.dpa1_graph_compress_energy_force(
                    None, None, None, None, None, None, None, False, 0
                )
        finally:
            if saved is None:
                os.environ.pop("DP_EXP_SKIP_SOURCE_CSR", None)
            else:
                os.environ["DP_EXP_SKIP_SOURCE_CSR"] = saved


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestForceRouteP3(unittest.TestCase):
    """P3.9: the force-assembly route resolution rules of the python drivers."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.case = CanonicalCase(torch.device("cuda"))

    @unittest.skipUnless(
        _kernels_python_available(), "requires the deepmd.kernels overlays"
    )
    def test_python_route_resolution_rules(self) -> None:
        from types import SimpleNamespace

        from deepmd.kernels.cuda.dpa1 import canonical

        graph = SimpleNamespace(
            edge_vec=self.case.edge_vec,
            destination_row_ptr=self.case.destination_row_ptr,
            source_order=self.case.source_order,
            source_row_ptr=self.case.source_row_ptr,
            source_csr_placeholder=False,
        )
        saved = {
            key: os.environ.get(key)
            for key in (
                "DP_COMPRESS_FORCE_ROUTE",
                "DP_FORCE_DETERMINISTIC",
                "DP_EXP_DETERMINISTIC_EDGE_ORDER",
            )
        }
        try:
            for key in saved:
                os.environ.pop(key, None)
            # A per-atom-virial request never leaves the fold.
            self.assertEqual(canonical._resolve_force_route(graph, True), "fold")
            # The placeholder mark keeps the fold (P3.8 linkage).
            marked = SimpleNamespace(
                edge_vec=graph.edge_vec,
                destination_row_ptr=graph.destination_row_ptr,
                source_order=None,
                source_row_ptr=None,
                source_csr_placeholder=True,
            )
            self.assertEqual(canonical._resolve_force_route(marked, False), "fold")
            # The environment overrides everything (measurement hook).
            os.environ["DP_COMPRESS_FORCE_ROUTE"] = "gather"
            self.assertEqual(canonical._resolve_force_route(marked, True), "gather")
            os.environ["DP_COMPRESS_FORCE_ROUTE"] = "fold"
            # A determinism request keeps the fold.
            os.environ["DP_FORCE_DETERMINISTIC"] = "1"
            self.assertEqual(canonical._resolve_force_route(graph, False), "fold")
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


@unittest.skipUnless(
    _kernels_python_available(), "requires the deepmd.kernels overlays"
)
class TestCanonicalFailFastP3(unittest.TestCase):
    """P3.10: an explicit canonical export refuses fp64 / resnet_dt models."""

    @staticmethod
    def _model(dtype=torch.float32, idt=False):
        from types import SimpleNamespace

        device = torch.device("cpu")
        se = SimpleNamespace(
            neuron=[32, 32, 32],
            mean=torch.zeros(5, 1, 4, dtype=dtype, device=device),
            stddev=torch.ones(5, 1, 4, dtype=dtype, device=device),
            type_embd_data=torch.zeros(16, 32, dtype=dtype, device=device),
        )
        descriptor = SimpleNamespace(
            get_geo_compress=lambda: True,
            _fused_eligible=lambda device: True,
            se_atten=se,
            compress_data=[torch.zeros(10, 32 * 6, dtype=dtype, device=device)],
        )
        layer = SimpleNamespace(
            w=torch.zeros(32, 16, dtype=dtype, device=device),
            idt=torch.zeros(16, device=device) if idt else None,
        )
        head = SimpleNamespace(
            w=torch.zeros(16, 4, dtype=dtype, device=device), idt=None
        )
        # numb_fparam makes fitting_eligible answer False cleanly, so the
        # escape-hatch assertion below needs no full fitting stub.
        fitting = SimpleNamespace(
            numb_fparam=1,
            nets=SimpleNamespace(_networks=[SimpleNamespace(layers=[layer, head])]),
        )
        return SimpleNamespace(
            atomic_model=SimpleNamespace(
                descriptor=descriptor,
                fitting_net=fitting,
                pair_excl=None,
                atom_excl=None,
            )
        )

    def test_fp64_model_is_refused_with_the_reason(self):
        from deepmd.kernels.cuda.dpa1 import canonical

        saved = os.environ.get("DP_ALLOW_CANONICAL_FALLBACK")
        os.environ.pop("DP_ALLOW_CANONICAL_FALLBACK", None)
        try:
            with self.assertRaisesRegex(ValueError, "not fp32"):
                canonical.canonical_model_eligible(self._model(torch.float64))
            with self.assertRaisesRegex(ValueError, "layer timestep"):
                canonical.canonical_model_eligible(self._model(idt=True))
            # The escape hatch restores the silent fallback (False, no raise).
            os.environ["DP_ALLOW_CANONICAL_FALLBACK"] = "1"
            self.assertFalse(
                canonical.canonical_model_eligible(self._model(torch.float64))
            )
        finally:
            if saved is None:
                os.environ.pop("DP_ALLOW_CANONICAL_FALLBACK", None)
            else:
                os.environ["DP_ALLOW_CANONICAL_FALLBACK"] = saved


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestNonBucketWidthP3(unittest.TestCase):
    """P3.2: the python table-padding helpers for a non-bucket table width.

    Evaluating a padded table at the next bucket width was a fork kernel
    extension and is not part of the master-aligned delivery; only the
    python helpers that build the padded tables are tested here.
    """

    NG = 48
    WIDTH = 64

    @unittest.skipUnless(
        _kernels_python_available(), "requires the deepmd.kernels overlays"
    )
    def test_padding_helpers(self):
        from types import SimpleNamespace

        from deepmd.kernels.cuda.dpa1.graph_compress import (
            mega_eligible,
            padded_compress_tables,
            padded_first_fitting_weight,
        )

        axis = 4
        tebd = 8
        desc = SimpleNamespace(
            se_atten=SimpleNamespace(neuron=[25, 25, self.NG]),
            compress_data=[torch.zeros(10, self.NG * 6, device=torch.device("cpu"))],
            type_embd_data=torch.zeros(9, self.NG, device=torch.device("cpu")),
        )
        self.assertTrue(mega_eligible(desc))
        table, gate, width, ng = padded_compress_tables(desc)
        self.assertEqual((width, ng), (self.WIDTH, self.NG))
        self.assertEqual(table.shape, (10, self.WIDTH * 6))
        self.assertEqual(gate.shape, (9, self.WIDTH))
        self.assertEqual(torch.count_nonzero(table[:, self.NG * 6 :]).item(), 0)
        weight = (
            torch.arange(1, (self.NG * axis + tebd) + 1, device=torch.device("cpu"))
            .float()
            .reshape(self.NG * axis + tebd, 1)
        )
        padded = padded_first_fitting_weight(weight, self.NG, self.WIDTH, axis, True)
        self.assertEqual(padded.shape[0], self.WIDTH * axis + tebd)
        self.assertTrue(torch.equal(padded[: self.NG * axis], weight[: self.NG * axis]))
        self.assertEqual(
            torch.count_nonzero(padded[self.NG * axis : self.WIDTH * axis]).item(), 0
        )
        self.assertTrue(
            torch.equal(padded[self.WIDTH * axis :], weight[self.NG * axis :])
        )


@unittest.skipUnless(_load_ops(), "requires CUDA GPU and P1 kernel library")
class TestExcludeTypesP3(unittest.TestCase):
    """P3.3: the python helper folding excluded type pairs into the gate.

    The ``-1`` gate-row sentinel the C++ kernels evaluated was a fork
    extension and is not part of the master-aligned delivery; only the
    python folding helper is tested here.
    """

    EXCLUDE: ClassVar[set[tuple[int, int]]] = {(0, 2), (2, 0)}

    @classmethod
    def setUpClass(cls) -> None:
        cls.case = CanonicalCase(torch.device("cuda"))
        cls.ntypes = round(cls.case.gate_table.shape[0] ** 0.5)

    @unittest.skipUnless(
        _kernels_python_available(), "requires the deepmd.kernels overlays"
    )
    def test_excluded_gate_table_folds_both_directions(self):
        from types import SimpleNamespace

        from deepmd.kernels.cuda.dpa1.graph_compress import (
            excluded_gate_table,
        )

        desc = SimpleNamespace(
            se_atten=SimpleNamespace(
                type_one_side=0,
                exclude_types=[(0, 2)],
            )
        )
        gate = (
            torch.arange(self.ntypes * self.ntypes, device=self.case.device)
            .float()
            .reshape(-1, 1)
            .expand(-1, self.case.width)
            .contiguous()
        )
        folded = excluded_gate_table(gate, desc)
        self.assertEqual(folded.shape, gate.shape)
        for row in range(self.ntypes * self.ntypes):
            center, neighbor = divmod(row, self.ntypes)
            if (center, neighbor) in self.EXCLUDE:
                self.assertTrue(
                    torch.all(folded[row] == -1.0),
                    f"row {row} ({center},{neighbor}) must be the sentinel",
                )
            else:
                self.assertTrue(torch.equal(folded[row], gate[row]))
        # Without exclusions the table is returned untouched.
        empty = SimpleNamespace(
            se_atten=SimpleNamespace(type_one_side=0, exclude_types=[])
        )
        self.assertIs(excluded_gate_table(gate, empty), gate)


if __name__ == "__main__":
    unittest.main()
