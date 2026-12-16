# SPDX-License-Identifier: LGPL-3.0-or-later
"""The empty neighbor slots of the TF backend in the PyTorch backends.

A TF-APUMD graph evaluates every slot of the neighbor list. A slot beyond
the real neighbors of a center holds a raw zero, ``-avg / std`` once
normalized, and adds it -- scaled by ``1 / nnei`` and paired with the output
of the geometric net there -- to the moment. The term is behind
``apumd_pad_slots``; the dense path of PT, the dense path of the dpmodel
reference and the graph path of its block carry it alike, and it has no
coordinate derivative.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
    build_apumd_gr2d_index,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    from_dense_quartet,
)
from deepmd.dpmodel.utils.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.kernels.cuda.dpa1.canonical import (
    _apumd_pad_moment_table,
    _cpu_pad_moment,
)
from deepmd.pt.model.descriptor.dpa1 import (
    DescrptDPA1 as PtDescrptDPA1,
)

NTYPES = 2
RCUT = 4.0
SEL = 6
NEURON = [5, 5, 5]
KW = {
    "rcut": RCUT,
    "rcut_smth": 0.5,
    "sel": [SEL],
    "ntypes": NTYPES,
    "attn_layer": 0,
    "axis_neuron": 4,
    "neuron": NEURON,
    "type_one_side": True,
    "smooth_type_embedding": True,
    "tebd_input_mode": "strip",
    "concat_output_tebd": False,
    "apumd_enable": True,
    "apumd_two_side_strip": True,
}


def _data(pad_slots: bool) -> dict:
    """The serialized APUMD descriptor, with the term on or off."""
    rng = np.random.default_rng(20261211)
    data = DescrptDPA1(**KW, apumd_pad_slots=pad_slots).serialize()
    data["@variables"]["davg"] = rng.normal(size=(NTYPES, SEL, 4))
    data["@variables"]["dstd"] = 0.5 + np.abs(rng.normal(size=(NTYPES, SEL, 4)))
    return data


def _numpy(value) -> np.ndarray:
    return value.detach().numpy() if isinstance(value, torch.Tensor) else value


class Paths:
    """One frame, the descriptor with and without the term, in three paths."""

    def __init__(self, coord: np.ndarray, atype: np.ndarray) -> None:
        self.data = _data(True)
        self.on = DescrptDPA1.deserialize(copy.deepcopy(self.data))
        off = copy.deepcopy(self.data)
        off["apumd_pad_slots"] = False
        self.off = DescrptDPA1.deserialize(off)
        (
            self.coord_ext,
            self.atype_ext,
            self.mapping,
            self.nlist,
        ) = extend_input_and_build_neighbor_list(
            coord, atype, RCUT, [SEL], mixed_types=True, box=None
        )
        self.atype = atype.reshape(-1)
        # the slots the TF backend holds beyond the real neighbors
        self.n_pad = SEL - (self.nlist >= 0).sum(-1).reshape(-1)
        self.pad = self.on.se_atten.apumd_pad_moment()
        self.axis = self.on.se_atten.axis_neuron

    def rows(self, count: np.ndarray) -> np.ndarray:
        """What ``count`` empty slots add to the rotation: (centers, ng, 3)."""
        return count[:, None, None] * self.pad[self.atype][:, 1:4, :].transpose(0, 2, 1)

    def descriptor_of_rows(self, count: np.ndarray) -> np.ndarray:
        """The descriptor of a moment made of ``count`` rows only."""
        moment = count[:, None, None] * self.pad[self.atype]  # (centers, 4, ng)
        gr = moment.transpose(0, 2, 1)  # (centers, ng, 4)
        full = np.matmul(gr, gr.transpose(0, 2, 1))  # (centers, ng, ng)
        return full.reshape(len(count), -1)[
            :, build_apumd_gr2d_index(gr.shape[1], self.axis)
        ]

    def dense(self, pad: bool) -> tuple[np.ndarray, np.ndarray]:
        descriptor = self.on if pad else self.off
        out = descriptor.call(self.coord_ext, self.atype_ext, self.nlist, self.mapping)
        return out[0][0], out[1][0]

    def graph(self, pad: bool) -> tuple[np.ndarray, np.ndarray]:
        descriptor = self.on if pad else self.off
        neighbor_graph = from_dense_quartet(self.coord_ext, self.nlist, self.mapping)
        grrg, rot_mat = descriptor.se_atten.call_graph(
            neighbor_graph, self.atype, type_embedding=descriptor.type_embedding.call()
        )
        return grrg, rot_mat

    def pt(self, pad: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        data = copy.deepcopy(self.data)
        data["apumd_pad_slots"] = pad
        descriptor = PtDescrptDPA1.deserialize(data)
        coord = torch.as_tensor(self.coord_ext).requires_grad_(True)
        out = descriptor(
            coord,
            torch.as_tensor(self.atype_ext),
            torch.as_tensor(self.nlist),
            torch.as_tensor(self.mapping),
        )
        return out[0][0], out[1][0], coord

    def evaluate(self, path: str, pad: bool) -> tuple[np.ndarray, np.ndarray]:
        """(descriptor, rotation) of one path."""
        if path == "pt":
            descriptor, rot, _ = self.pt(pad)
            return _numpy(descriptor), _numpy(rot)
        return getattr(self, path)(pad)


@pytest.fixture
def close() -> Paths:
    """Five atoms of two types, four neighbors each: two slots are empty."""
    rng = np.random.default_rng(7)
    coord = rng.uniform(-1.5, 1.5, size=(1, 5, 3))
    atype = rng.integers(0, NTYPES, size=(1, 5)).astype(np.int64)
    paths = Paths(coord, atype)
    assert sorted(paths.n_pad) == [2, 2, 2, 2, 2]
    return paths


def test_pt_and_the_reference_agree_on_the_descriptor(close):
    reference, rot = close.dense(True)
    descriptor, pt_rot, _ = close.pt(True)
    np.testing.assert_allclose(_numpy(descriptor), reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(_numpy(pt_rot), rot, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("path", ["dense", "graph", "pt"])
def test_the_term_is_the_empty_slots_times_the_row(close, path):
    """With and without the term differ by the rows of the empty slots."""
    descriptor, rot = close.evaluate(path, True)
    plain_descriptor, plain_rot = close.evaluate(path, False)
    assert np.abs(descriptor - plain_descriptor).max() > 1e-3
    # the rotation is linear in the moment
    np.testing.assert_allclose(
        rot - plain_rot, close.rows(close.n_pad), rtol=0, atol=1e-12
    )


def test_the_term_moves_the_descriptor_alike_in_pt_and_the_reference(close):
    dense = close.dense(True)[0] - close.dense(False)[0]
    converted = close.pt(True)[0] - close.pt(False)[0]
    np.testing.assert_allclose(_numpy(converted), dense, rtol=1e-12, atol=1e-12)


def test_a_center_without_neighbors_holds_every_slot_empty():
    """No neighbor at all: the moment is ``nnei`` rows and the descriptor
    their product, in all three paths.
    """
    coord = np.array([[[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, 30.0, 0.0]]])
    atype = np.array([[0, 1, 0]], dtype=np.int64)
    alone = Paths(coord, atype)
    assert (alone.n_pad == SEL).all()
    for path in ("dense", "graph", "pt"):
        descriptor, rot = alone.evaluate(path, True)
        np.testing.assert_allclose(
            rot, alone.rows(alone.n_pad), rtol=0, atol=1e-12, err_msg=path
        )
        np.testing.assert_allclose(
            descriptor,
            alone.descriptor_of_rows(alone.n_pad),
            rtol=1e-12,
            atol=1e-12,
            err_msg=path,
        )


def test_the_term_has_no_coordinate_derivative(close):
    """The rows are constants: the gradient of the moment does not move."""
    gradients = []
    for pad in (True, False):
        _, rot, coord = close.pt(pad)
        gradients.append(torch.autograd.grad(rot.sum(), coord, retain_graph=True)[0])
    assert gradients[0].abs().max() > 1e-3
    np.testing.assert_allclose(
        _numpy(gradients[0]), _numpy(gradients[1]), rtol=0, atol=0
    )


@pytest.mark.parametrize("backend", [DescrptDPA1, PtDescrptDPA1])
def test_the_term_needs_the_apumd_descriptor(backend):
    """It is defined for an APUMD descriptor with a smooth switch only."""
    with pytest.raises(ValueError, match="apumd_pad_slots is defined for an APUMD"):
        backend(
            **{
                **KW,
                "apumd_enable": False,
                "apumd_two_side_strip": False,
                "apumd_pad_slots": True,
            }
        )


def test_the_flag_is_written_only_when_set():
    assert "apumd_pad_slots" not in _data(False)
    assert _data(True)["apumd_pad_slots"] is True
    restored = DescrptDPA1.deserialize(copy.deepcopy(_data(True)))
    assert restored.se_atten._apumd_pad_slots is True


def test_the_row_is_the_raw_zero_environment_through_the_geometric_net(close):
    """``-avg / std`` of the first component, ``1 / nnei``, the net there."""
    block = close.on.se_atten
    ng = block.filter_neuron[-1]
    environment = -block.mean[:, 0, :] / block.stddev[:, 0, :]
    network = block.embeddings[0].call(environment[:, None, :1])[:, 0, :]
    expected = environment[:, :, None] / block.nnei * network[:, None, :]
    assert close.pad.shape == (NTYPES, 4, ng)
    np.testing.assert_allclose(close.pad, expected, rtol=1e-14, atol=1e-14)


def test_the_table_of_the_frozen_program():
    """fp32, one row per gate-table row, zero where there is nothing."""
    descriptor = DescrptDPA1.deserialize(_data(True))
    table = _apumd_pad_moment_table(descriptor, width=8, ng=5, types=3)
    assert table.dtype == torch.float32
    assert tuple(table.shape) == (3, 4, 8)
    got = table.numpy()
    np.testing.assert_allclose(
        got[:NTYPES, :, :5],
        descriptor.se_atten.apumd_pad_moment(),
        rtol=1e-6,
        atol=1e-7,
    )
    assert not got[NTYPES:].any()
    assert not got[:, :, 5:].any()


@pytest.mark.parametrize("mode", [2, 1])
@pytest.mark.parametrize("concatenate", [0, 1])
def test_the_cpu_reference_adds_the_rows_before_the_fitting(mode, concatenate):
    """The CPU dispatch of the fused operator: the rows go into the moment,
    the descriptor row is rebuilt from it, the type embedding is kept.
    """
    rng = np.random.default_rng(11)
    rows, basis, width, axis, tebd = 3, 4, 5, 4, 2
    moment = rng.normal(size=(rows, basis, width))
    descriptor = rng.normal(size=(rows, width * axis + tebd))
    pad_moment = rng.normal(size=(4, basis, width))
    atype = np.array([0, 3, 2])
    edges = np.array([3, 0, 3])
    got_moment, got_descriptor = _cpu_pad_moment(
        torch.tensor(moment),
        torch.tensor(descriptor),
        torch.tensor(pad_moment),
        torch.tensor(np.concatenate([[0], np.cumsum(edges)]), dtype=torch.int64),
        torch.tensor(atype, dtype=torch.int64),
        float(SEL),
        mode,
        concatenate,
        axis,
    )
    expected_moment = moment + pad_moment[atype] * (SEL - edges)[:, None, None]
    np.testing.assert_array_equal(got_moment, expected_moment)
    gr = expected_moment.transpose(0, 2, 1)  # (rows, width, basis)
    if mode == 2:
        # the wrapped columns of APUMD
        full = np.matmul(gr, gr.transpose(0, 2, 1)).reshape(rows, -1)
        expected = full[:, build_apumd_gr2d_index(width, axis)]
    else:
        expected = np.matmul(gr, gr[:, :axis, :].transpose(0, 2, 1)).reshape(rows, -1)
    if concatenate:
        expected = np.concatenate([expected, descriptor[:, width * axis :]], axis=1)
    np.testing.assert_allclose(got_descriptor, expected, rtol=1e-14)
