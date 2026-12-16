# SPDX-License-Identifier: LGPL-3.0-or-later
"""ZBL switch operators of the compact canonical DP+ZBL deployment graph.

On a synthetic destination-major graph, at the torch.ops level:

* ``zbl_switch_prepare`` returns the switched seeds and the tabulated energy
  of every node, against the dense DP+ZBL model;
* ``zbl_switch_force`` returns the tabulated energy, the pair force and the
  gradient of the switch, against autograd references over the positions and
  over the edge vectors;
* with the kernel library on a CUDA device, the operators agree with their
  CPU references;
* composed with a stand-in of the learned operator that carries the seed
  semantics of the fused DPA1 operator, they reproduce the DP+ZBL model.
"""

import dataclasses
import os

import numpy as np
import pytest
import torch

from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.dpmodel.atomic_model.pairtab_atomic_model import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    NeighborGraph,
)
from deepmd.kernels.cuda.dpa1 import (
    canonical as dpa1_canonical,
)
from deepmd.kernels.cuda.dpa1 import (
    zbl_switch,
)
from deepmd.pt_expt.model import (
    get_model,
)
from deepmd.pt_expt.model.graph_lower import (
    canonical_lower_evaluator,
)
from deepmd.pt_expt.model.make_model import (
    fused_atom_bias,
)
from deepmd.pt_expt.utils import (
    env,
)
from deepmd.pt_expt.utils.canonical_graph import (
    CanonicalGraph,
    neighbor_graph_from_canonical,
)

# source/tests/pt/__init__.py pins the default device to an invalid cuda ordinal
# on purpose; the references here build their tensors without an explicit device.
try:
    torch.set_default_device("cpu")
except Exception:
    pass

TYPE_MAP = ["a", "b"]
RCUT = 4.0
SW_RMIN = 1.0
SW_RMAX = 2.0
SMIN_ALPHA = 0.1
# the switches of the hand-written CUDA routes, as the CPU tracing of the freeze lists them
CUDA_LEVELS = (
    "DP_CUDA_INFER",
    "DP_TRITON_INFER",
    "DP_CUTILE_INFER",
    "DP_CUTE_INFER",
    "DP_CUDA_TRAIN",
    "DP_AMP_INFER",
)

SCHEMA_PREPARE = (
    "zbl_switch_prepare(Tensor edge_vec, Tensor source, Tensor "
    "destination_row_ptr, Tensor atype, Tensor table_info, Tensor "
    "table_data, Tensor ownership, float smin_alpha, float sw_rmin, float "
    "sw_rmax, float rcut) -> (Tensor dp_seed, Tensor zbl_seed, Tensor "
    "zbl_energy)"
)
SCHEMA_FORCE = (
    "zbl_switch_force(Tensor edge_vec, Tensor source, Tensor "
    "destination_row_ptr, Tensor atype, Tensor table_info, Tensor "
    "table_data, Tensor dp_seed, Tensor zbl_seed, Tensor zbl_energy, Tensor "
    "dp_atom_energy, float smin_alpha, float sw_rmin, float sw_rmax, float "
    "rcut, Tensor n_node, bool want_atom_virial) -> (Tensor energy, Tensor "
    "atom_energy, Tensor force, Tensor virial, Tensor atom_virial)"
)


def _library() -> str:
    """Path of the standalone kernel library, as the other kernel tests find it."""
    try:
        from deepmd.env import SHARED_LIB_DIR

        default = str(SHARED_LIB_DIR / "libdeepmd_kernels_cuda.so")
    except Exception:
        default = ""
    return os.environ.get("DP_KERNELS_CUDA_LIB", default)


def _cuda_available() -> bool:
    """Whether a CUDA device serves torch; a CPU build raises instead of answering."""
    if torch.version.cuda is None:
        return False
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


_CUDA_OPS = False
if _cuda_available() and os.path.isfile(_library()):
    torch.ops.load_library(_library())
    _CUDA_OPS = zbl_switch.op_available()


_definitions: list[torch.library.Library] = []


@pytest.fixture(scope="module", autouse=True)
def _operators():
    """The operators of the library, or their schemas for the CPU references."""
    if zbl_switch.op_available():
        # The library owns the schemas; the copies above must not drift.
        assert (
            str(torch.ops.deepmd.zbl_switch_prepare.default._schema)
            == "deepmd::" + SCHEMA_PREPARE
        )
        assert (
            str(torch.ops.deepmd.zbl_switch_force.default._schema)
            == "deepmd::" + SCHEMA_FORCE
        )
    else:
        definitions = torch.library.Library("deepmd", "FRAGMENT")
        definitions.define(SCHEMA_PREPARE)
        definitions.define(SCHEMA_FORCE)
        # A library owns its definitions only for as long as it lives.
        _definitions.append(definitions)
    zbl_switch.ensure_registered()


@pytest.fixture
def cpu_backend():
    """The pt_expt backend on the CPU, as for the CPU tracing of the freeze.

    The reference model and its inputs live on the CPU; on a host with a CUDA
    device the backend would otherwise build the model there.
    """
    saved_device = env.DEVICE
    saved_levels = {name: os.environ.get(name) for name in CUDA_LEVELS}
    env.DEVICE = torch.device("cpu")
    os.environ.update(dict.fromkeys(CUDA_LEVELS, "0"))
    try:
        yield
    finally:
        env.DEVICE = saved_device
        for name, value in saved_levels.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _pair_table_file(path):
    """Table of a smooth repulsion, one column per pair of the two types."""
    rr = 0.5 + 0.01 * np.arange(361)
    tab = [rr]
    for ti in range(2):
        for tj in range(ti, 2):
            tab.append((1.0 + 0.5 * (ti + 1) * (tj + 2)) * np.exp(-rr / 0.3))
    np.savetxt(path, np.stack(tab, axis=1), fmt="%.8f")
    return str(path)


def _pair(tmp_path):
    return PairTabAtomicModel(
        tab_file=_pair_table_file(tmp_path / "table.txt"),
        rcut=RCUT,
        sel=[40, 40],
        type_map=TYPE_MAP,
    )


def _learned():
    ds = DescrptDPA1(rcut=RCUT, rcut_smth=0.5, sel=[40, 40], ntypes=2, attn_layer=0)
    ft = InvarFitting("energy", 2, ds.get_dim_out(), 1, mixed_types=True)
    return DPAtomicModel(ds, ft, type_map=TYPE_MAP)


def _composition(tmp_path, smin_alpha=SMIN_ALPHA):
    return DPZBLLinearEnergyAtomicModel(
        _learned(),
        _pair(tmp_path),
        sw_rmin=SW_RMIN,
        sw_rmax=SW_RMAX,
        type_map=TYPE_MAP,
        smin_alpha=smin_alpha,
    )


def _pt_model(tab_file, zbl=True):
    """The DP+ZBL model of the pt_expt backend, on torch parameters."""
    config = {
        "type_map": TYPE_MAP,
        "descriptor": {
            "type": "dpa1",
            "rcut_smth": 0.5,
            "rcut": RCUT,
            "sel": 40,
            "neuron": [8, 16],
            "axis_neuron": 4,
            "attn_layer": 0,
            "activation_function": "tanh",
            "seed": 20261207,
        },
        "fitting_net": {"type": "ener", "neuron": [16, 16], "seed": 20261207},
    }
    if zbl:
        config.update(
            use_srtab=tab_file,
            smin_alpha=SMIN_ALPHA,
            sw_rmin=SW_RMIN,
            sw_rmax=SW_RMAX,
        )
    return get_model(config)


def _system(seed=20261207):
    """A dense cluster of two types plus separated dimers beyond the switch.

    The cluster holds close pairs, fully tabulated, and pairs inside the
    switch; a dimer lies past the switch, so its atoms keep the full weight
    of the learned model.
    """
    rng = np.random.default_rng(seed)
    while True:
        cluster = rng.uniform(0.0, 3.0, size=(20, 3))
        rr = np.linalg.norm(cluster[:, None] - cluster[None], axis=-1)
        rr += np.eye(20) * 1e9
        if rr.min() > 0.55:
            break
    dimers = np.array(
        [
            [9.0, 0.0, 0.0],
            [11.6, 0.0, 0.0],
            [9.0, 5.0, 0.0],
            [11.6, 5.0, 0.0],
            [9.0, 10.0, 0.0],
            [11.6, 10.0, 0.0],
        ]
    )
    pos = np.concatenate((cluster, dimers))
    atype = rng.integers(0, 2, size=pos.shape[0]).astype(np.int64)
    return torch.tensor(pos, dtype=torch.float64), torch.tensor(atype)


def _graph(pos, atype, dtype=torch.float64):
    """Destination-major graph of every ordered pair closer than the cutoff."""
    count = pos.shape[0]
    delta = pos[None, :, :] - pos[:, None, :]
    rr = torch.linalg.vector_norm(delta, dim=-1)
    mask = (rr < RCUT) & ~torch.eye(count, dtype=torch.bool)
    destination, source = mask.nonzero(as_tuple=True)
    counts = mask.sum(dim=1)
    n_node = torch.tensor([count], dtype=torch.int64)
    return CanonicalGraph(
        n_node=n_node,
        n_local=n_node,
        source=source.to(torch.int64),
        edge_vec=delta[destination, source].to(dtype),
        destination_row_ptr=torch.cat(
            (counts.new_zeros(1, dtype=torch.int64), counts.cumsum(0))
        ),
        source_row_ptr=torch.zeros(2, dtype=torch.int64),
        source_order=torch.zeros(2, dtype=torch.int64),
    )


def _tables(pair):
    return (
        torch.as_tensor(np.asarray(pair.tab_info)[:2]),
        torch.as_tensor(np.asarray(pair.tab_data)),
    )


def _prepare(graph, atype, pair, ownership, **kwargs):
    table_info, table_data = _tables(pair)
    return torch.ops.deepmd.zbl_switch_prepare(
        graph.edge_vec,
        graph.source,
        graph.destination_row_ptr,
        atype,
        table_info,
        table_data,
        ownership,
        SMIN_ALPHA,
        SW_RMIN,
        SW_RMAX,
        RCUT,
        **kwargs,
    )


def _scatter(graph, gradient, n_node):
    """Force, per-node virial and frame virial of the edge gradients."""
    from deepmd.kernels.cuda.dpa1.zbl_switch import (
        _row_nodes,
    )

    node_count = graph.destination_row_ptr.shape[0] - 1
    destination = _row_nodes(graph.destination_row_ptr)
    source = graph.source.to(torch.int64)
    force = (
        torch.zeros(node_count, 3, dtype=gradient.dtype)
        .index_add(0, destination, gradient)
        .index_add(0, source, -gradient)
    )
    terms = (-gradient[:, :, None] * graph.edge_vec.detach()[:, None, :]).reshape(-1, 9)
    node_virial = torch.zeros(node_count, 9, dtype=gradient.dtype).index_add(
        0, source, terms
    )
    frame_count = n_node.shape[0]
    frame = torch.repeat_interleave(
        torch.arange(frame_count, dtype=torch.int64), n_node.to(torch.int64)
    )
    virial = torch.zeros(frame_count, 9, dtype=gradient.dtype).index_add(
        0, frame, node_virial
    )
    return force, node_virial, virial


def test_prepare_matches_dense_model(tmp_path):
    pair = _pair(tmp_path)
    am = _composition(tmp_path)
    pos, atype = _system()
    graph = _graph(pos, atype)
    ownership = torch.ones(pos.shape[0], dtype=torch.bool)
    ownership[-3:] = False  # halo nodes
    # A column per node: the shape of the kernel and of the fake tensor.
    dp_seed, zbl_seed, zbl_energy = _prepare(graph, atype, pair, ownership)
    assert dp_seed.shape == zbl_seed.shape == zbl_energy.shape == (pos.shape[0], 1)
    # The dense references on a NeighborGraph view of the same edges.
    counts = graph.destination_row_ptr[1:] - graph.destination_row_ptr[:-1]
    edge_index = np.stack(
        (
            graph.source.numpy(),
            np.repeat(np.arange(pos.shape[0]), counts.numpy()),
        )
    )
    view = NeighborGraph(
        n_node=graph.n_node.numpy(),
        edge_index=edge_index,
        edge_vec=graph.edge_vec.numpy(),
        edge_mask=np.ones(edge_index.shape[1], dtype=bool),
    )
    dp_weight, zbl_weight = am._compute_weight_graph(view, atype.numpy())
    energy = pair.forward_atomic_graph(view, atype.numpy())["energy"]
    own = ownership.numpy().astype(np.float64).reshape(-1, 1)
    np.testing.assert_allclose(
        dp_seed.numpy(), np.asarray(dp_weight) * own, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        zbl_seed.numpy(), np.asarray(zbl_weight) * own, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        zbl_energy.numpy(), np.asarray(energy), rtol=1e-12, atol=1e-12
    )
    # close, switching and far atoms are all present
    coef = np.asarray(zbl_weight).reshape(-1)
    assert coef.max() > 1.0 - 1e-12
    assert np.any((coef > 1e-6) & (coef < 1.0 - 1e-6))
    assert coef.min() == pytest.approx(0.0, abs=1e-12)


def test_force_matches_autograd(tmp_path):
    from deepmd.kernels.cuda.dpa1.zbl_switch import (
        _row_nodes,
        _switch_seeds,
    )

    pair = _pair(tmp_path)
    pos, atype = _system()
    graph = _graph(pos, atype)
    ownership = torch.ones(pos.shape[0], dtype=torch.bool)
    dp_seed, zbl_seed, zbl_energy = _prepare(graph, atype, pair, ownership)
    table_info, table_data = _tables(pair)
    # Arbitrary learned energies behind the atomic energies of the learned
    # operator.
    generator = torch.Generator().manual_seed(5)
    learned = torch.randn(pos.shape[0], dtype=torch.float64, generator=generator)
    dp_atom_energy = dp_seed.reshape(-1) * learned
    energy, atom_energy, force, virial, atom_virial = torch.ops.deepmd.zbl_switch_force(
        graph.edge_vec,
        graph.source,
        graph.destination_row_ptr,
        atype,
        table_info,
        table_data,
        dp_seed,
        zbl_seed,
        zbl_energy,
        dp_atom_energy,
        SMIN_ALPHA,
        SW_RMIN,
        SW_RMAX,
        RCUT,
        graph.n_node,
        True,
    )
    assert atom_virial.shape == (pos.shape[0], 9)
    own = ownership.to(torch.float64)

    # Reference 1: the positions are the leaves, the force is minus their
    # gradient of the switched energy.
    position = pos.clone().requires_grad_(True)
    destination = _row_nodes(graph.destination_row_ptr)
    source = graph.source.to(torch.int64)
    dp_weight, zbl_weight, tabulated = _switch_seeds(
        position[source] - position[destination],
        destination,
        source,
        atype,
        table_info,
        table_data,
        SMIN_ALPHA,
        SW_RMIN,
        SW_RMAX,
        RCUT,
        own,
    )
    total = (dp_weight * learned).sum() + (zbl_weight * tabulated).sum()
    force_ref = -torch.autograd.grad(total, position)[0]
    torch.testing.assert_close(force, force_ref, rtol=1e-10, atol=1e-12)

    # Reference 2: the edge vectors are the leaves; the per-node virial of the
    # dense and graph routes attributes -g (x) r to the source node.
    leaf = graph.edge_vec.clone().requires_grad_(True)
    dp_weight, zbl_weight, tabulated = _switch_seeds(
        leaf,
        destination,
        source,
        atype,
        table_info,
        table_data,
        SMIN_ALPHA,
        SW_RMIN,
        SW_RMAX,
        RCUT,
        own,
    )
    total = (dp_weight * learned).sum() + (zbl_weight * tabulated).sum()
    gradient = torch.autograd.grad(total, leaf)[0]
    _, node_virial_ref, virial_ref = _scatter(
        dataclasses.replace(graph, edge_vec=leaf), gradient, graph.n_node
    )
    torch.testing.assert_close(virial, virial_ref, rtol=1e-10, atol=1e-12)

    # Reference 3: the energy argument of a node carries a constant on top of
    # its table, the bias of the tabulated child; the switch rides on it.
    tab_bias = torch.randn(pos.shape[0], dtype=torch.float64, generator=generator)
    biased = torch.ops.deepmd.zbl_switch_force(
        graph.edge_vec,
        graph.source,
        graph.destination_row_ptr,
        atype,
        table_info,
        table_data,
        dp_seed,
        zbl_seed,
        zbl_energy + tab_bias[:, None],
        dp_atom_energy,
        SMIN_ALPHA,
        SW_RMIN,
        SW_RMAX,
        RCUT,
        graph.n_node,
        True,
    )
    position = pos.clone().requires_grad_(True)
    dp_weight, zbl_weight, tabulated = _switch_seeds(
        position[source] - position[destination],
        destination,
        source,
        atype,
        table_info,
        table_data,
        SMIN_ALPHA,
        SW_RMIN,
        SW_RMAX,
        RCUT,
        own,
    )
    total = (dp_weight * learned).sum() + (zbl_weight * (tabulated + tab_bias)).sum()
    torch.testing.assert_close(
        biased[2], -torch.autograd.grad(total, position)[0], rtol=1e-10, atol=1e-12
    )
    torch.testing.assert_close(
        biased[1], zbl_seed * (zbl_energy + tab_bias[:, None]), rtol=1e-10, atol=1e-12
    )
    torch.testing.assert_close(atom_virial, node_virial_ref, rtol=1e-10, atol=1e-12)
    # the tabulated energy alone is what the operator reports
    reported = zbl_seed.reshape(-1, 1) * zbl_energy.reshape(-1, 1)
    torch.testing.assert_close(atom_energy, reported, rtol=1e-14, atol=0.0)
    torch.testing.assert_close(
        energy, reported.sum().reshape(1, 1), rtol=1e-14, atol=0.0
    )
    # without the request the per-node virial is empty
    *_, atom_virial_off = torch.ops.deepmd.zbl_switch_force(
        graph.edge_vec,
        graph.source,
        graph.destination_row_ptr,
        atype,
        table_info,
        table_data,
        dp_seed,
        zbl_seed,
        zbl_energy,
        dp_atom_energy,
        SMIN_ALPHA,
        SW_RMIN,
        SW_RMAX,
        RCUT,
        graph.n_node,
        False,
    )
    assert atom_virial_off.shape == (0, 9)


def _stand_in(learned):
    """The single fused operator: the learned energy behind a frozen seed."""

    def evaluate(
        desc, fit, graph, atype, type_embedding, seed, atom_bias, do_atomic_virial
    ):
        view = neighbor_graph_from_canonical(graph, atype.shape[0])
        raw = learned.forward_common_atomic_graph(view, atype)["energy"].reshape(-1)
        # The operator adds its bias argument to the network output alone.
        fitting_bias = torch.as_tensor(np.asarray(fit.bias_atom_e).reshape(-1))[atype]
        child_bias = torch.as_tensor(np.asarray(learned.out_bias[0, :, 0]))[atype]
        raw = raw - fitting_bias - child_bias + atom_bias[atype]
        atom_energy = raw * seed
        gradient = torch.autograd.grad(atom_energy.sum(), graph.edge_vec)[0]
        force, node_virial, virial = _scatter(graph, gradient, graph.n_node)
        frame = torch.repeat_interleave(
            torch.arange(graph.n_node.shape[0], dtype=torch.int64),
            graph.n_node.to(torch.int64),
        )
        energy = torch.zeros(graph.n_node.shape[0], 1, dtype=raw.dtype).index_add(
            0, frame, atom_energy[:, None]
        )
        return (
            energy,
            atom_energy.detach().reshape(-1, 1),
            force,
            virial,
            node_virial if do_atomic_virial else raw.new_empty(0, 9),
        )

    return evaluate


@pytest.mark.usefixtures("cpu_backend")
def test_composition_reproduces_the_model(tmp_path, monkeypatch):
    model = _pt_model(_pair_table_file(tmp_path / "table.txt"))
    am = model.atomic_model
    learned, pair = am.models
    # The statistics of the parts do not weigh the same in the composition:
    # the bias of a child rides its own term through the switch, the one of
    # the composition sits on the switched sum. None of them is zero here.
    with torch.no_grad():
        am.out_bias.copy_(torch.tensor([[[-0.8], [1.1]]], dtype=am.out_bias.dtype))
        learned.out_bias.copy_(torch.tensor([[[0.6], [-0.4]]], dtype=am.out_bias.dtype))
        pair.out_bias.copy_(torch.tensor([[[-1.7], [0.2]]], dtype=am.out_bias.dtype))
        learned.fitting_net.bias_atom_e.copy_(
            torch.tensor([[0.5], [-1.3]], dtype=learned.fitting_net.bias_atom_e.dtype)
        )
    pos, atype = _system()
    # The model itself is the reference: its graph route derives the force,
    # the virial and the per-node virial through autograd.
    reference = model(pos[None], atype[None], None, do_atomic_virial=True)
    graph = _graph(pos, atype)
    graph = dataclasses.replace(graph, edge_vec=graph.edge_vec.requires_grad_(True))
    monkeypatch.setattr(
        dpa1_canonical,
        "dpa1_canonical_compress_energy_force",
        _stand_in(learned),
    )
    energy, atom_energy, force, virial, atom_virial = (
        zbl_switch.dpzbl_canonical_energy_force(
            am,
            learned,
            graph,
            atype,
            learned.descriptor.graph_type_embedding_table(),
            torch.ones(pos.shape[0], dtype=torch.bool),
            fused_atom_bias(learned, learned),
            True,
        )
    )
    torch.testing.assert_close(energy, reference["energy"], rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(
        atom_energy.reshape(1, -1, 1), reference["atom_energy"], rtol=1e-11, atol=1e-12
    )
    torch.testing.assert_close(
        force.reshape(1, -1, 3), reference["force"], rtol=1e-11, atol=1e-11
    )
    torch.testing.assert_close(
        virial.reshape(1, 9), reference["virial"], rtol=1e-11, atol=1e-11
    )
    torch.testing.assert_close(
        atom_virial.reshape(1, -1, 9),
        reference["atom_virial"],
        rtol=1e-11,
        atol=1e-11,
    )


def test_frame_index_follows_the_frame_sizes():
    from deepmd.kernels.cuda.dpa1.zbl_switch import (
        _frame_of_node,
    )

    assert _frame_of_node(torch.tensor([2, 3, 1]), 6).tolist() == [0, 0, 1, 1, 1, 2]
    assert _frame_of_node(torch.tensor([4]), 4).tolist() == [0, 0, 0, 0]


def test_evaluator_names_the_zbl_switch(tmp_path, monkeypatch):
    tab_file = _pair_table_file(tmp_path / "table.txt")
    model = _pt_model(tab_file)
    plain = _pt_model(tab_file, zbl=False)
    # Uncompressed, the learned child is refused by the fused operator.
    assert canonical_lower_evaluator(model) is None
    eligible = (id(model.atomic_model.models[0]), id(plain.atomic_model))

    def learned_children_only(candidate):
        # The fused DPA1 operator answers for the learned child alone; the
        # composition itself has no descriptor.
        return id(getattr(candidate, "atomic_model", None)) in eligible

    monkeypatch.setattr(
        dpa1_canonical, "canonical_model_eligible", learned_children_only
    )
    assert canonical_lower_evaluator(model) == "dpa1_zbl"
    # a plain energy model keeps its own evaluator
    assert canonical_lower_evaluator(plain) == "dpa1"


@pytest.mark.skipif(
    not _CUDA_OPS,
    reason="the kernel library with the ZBL switch operators is not loaded",
)
def test_cuda_operators_match_cpu_references(tmp_path):
    pair = _pair(tmp_path)
    pos, atype = _system()
    graph = _graph(pos, atype, dtype=torch.float32)
    ownership = torch.ones(pos.shape[0], dtype=torch.bool)
    ownership[-3:] = False
    table_info, table_data = _tables(pair)
    generator = torch.Generator().manual_seed(5)
    learned = torch.randn(pos.shape[0], dtype=torch.float64, generator=generator)
    # A constant on top of the table of every node: the bias of the tabulated
    # child, which the force operator takes through the switch.
    tab_bias = torch.linspace(-0.3, 0.5, pos.shape[0], dtype=torch.float64)

    def run(device):
        inputs = [
            graph.edge_vec.to(device),
            graph.source.to(device),
            graph.destination_row_ptr.to(device),
            atype.to(device),
            table_info.to(device),
            table_data.to(device),
        ]
        seeds = torch.ops.deepmd.zbl_switch_prepare(
            *inputs, ownership.to(device), SMIN_ALPHA, SW_RMIN, SW_RMAX, RCUT
        )
        out = torch.ops.deepmd.zbl_switch_force(
            *inputs,
            seeds[0],
            seeds[1],
            seeds[2] + tab_bias.to(device)[:, None],
            seeds[0].reshape(-1) * learned.to(device),
            SMIN_ALPHA,
            SW_RMIN,
            SW_RMAX,
            RCUT,
            graph.n_node.to(device),
            True,
        )
        return seeds, out

    reference_seeds, reference = run("cpu")
    seeds, out = run("cuda")
    for actual, expected in zip(seeds + out, reference_seeds + reference, strict=True):
        # double math with a different reduction order; the force and the
        # virial in fixed-point words of 2^-32
        actual = actual.cpu()
        if actual.dtype == torch.float64 and actual.shape[-1] in (3, 9):
            torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-7)
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-13)
