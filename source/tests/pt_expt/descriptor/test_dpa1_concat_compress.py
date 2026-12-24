# SPDX-License-Identifier: LGPL-3.0-or-later
"""One- and two-sided DPA1 concat compression on dense and graph inputs."""

import dataclasses
from typing import (
    Any,
)

import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.utils.neighbor_graph import (
    from_dense_quartet,
)
from deepmd.kernels.cuda.dpa1 import (
    canonical,
)
from deepmd.pt_expt.descriptor.concat_table import (
    _table_rows,
)
from deepmd.pt_expt.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.pt_expt.fitting import (
    InvarFitting,
)
from deepmd.pt_expt.kernels.triton.dpa1.activation import (
    TRITON_AVAILABLE,
)
from deepmd.pt_expt.kernels.triton.dpa1.concat_table import (
    lookup,
)
from deepmd.pt_expt.model import (
    EnergyModel,
)
from deepmd.pt_expt.utils import (
    env,
)
from deepmd.pt_expt.utils.canonical_graph import (
    canonical_graph_from_neighbor_graph,
    canonical_index_bytes,
)


def _descriptor(**options: Any) -> DescrptDPA1:
    config = {
        "rcut": 4.0,
        "rcut_smth": 0.5,
        "sel": 4,
        "ntypes": 3,
        "neuron": [8, 8, 8],
        "axis_neuron": 2,
        "tebd_dim": 4,
        "tebd_input_mode": "concat",
        "type_one_side": True,
        "attn_layer": 0,
        "set_davg_zero": True,
        "seed": 1,
    }
    desc = DescrptDPA1(**(config | options)).to(env.DEVICE).eval()
    # A single table per neighbor must work for all center normalizations.
    desc.se_atten.stddev[0].fill_(0.7)
    desc.se_atten.stddev[2].fill_(1.4)
    return desc


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.1, 0.2, 0.0], [0.0, 1.3, 0.4]]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    types = torch.tensor([[2, 0, 1]], device=env.DEVICE)
    nlist = torch.tensor(
        [[[1, 2, -1, -1], [0, 2, -1, -1], [0, 1, -1, -1]]], device=env.DEVICE
    )
    return coord, types, nlist


@pytest.mark.parametrize("precision,tol", [("float32", 2e-5), ("float64", 1e-8)])
@pytest.mark.parametrize("activation", ["tanh", "silu"])
@pytest.mark.parametrize("one_side", [True, False])
def test_concat_compression(
    precision: str,
    tol: float,
    activation: str,
    one_side: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare values and coordinate derivatives before and after a round trip."""
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    monkeypatch.setenv("DP_TRITON_INFER", "0")
    desc = _descriptor(
        precision=precision, activation_function=activation, type_one_side=one_side
    )
    xyz, types, nlist = _inputs()

    def evaluate(model: DescrptDPA1, graph: bool) -> tuple[torch.Tensor, ...]:
        coord = xyz.clone().requires_grad_()
        if graph:
            mapping = torch.arange(3, device=env.DEVICE)[None]
            edges = from_dense_quartet(coord, nlist, mapping, compact=False)
            value, rot = model.call_graph(
                edges, types.flatten(), type_embedding=model.type_embedding.call()
            )
        else:
            value, rot, *_ = model(coord, types, nlist)
        (grad,) = torch.autograd.grad(value.sum(), coord)
        return value.detach(), rot.detach(), grad

    expected = [evaluate(desc, graph) for graph in (False, True)]
    desc.enable_compression(0.8)
    restored = DescrptDPA1.deserialize(desc.serialize()).to(env.DEVICE).eval()
    for model in (desc, restored):
        assert model.uses_graph_lower() and model.supports_graph_export()
        assert model.graph_edge_dtype() == "float64"
        assert not model._fused_eligible("cuda")  # The strip-only CUDA path.
        assert not model.tebd_compress
        assert model.compress_data[0].shape[0] == (3 if one_side else 9)
        assert not model.compress_data[0].requires_grad
        for graph, reference in zip((False, True), expected, strict=True):
            actual = evaluate(model, graph)
            torch.testing.assert_close(actual, reference, atol=tol, rtol=tol)


@pytest.mark.skipif(not TRITON_AVAILABLE, reason="Triton not installed")
@pytest.mark.parametrize("one_side", [True, False])
def test_concat_graph_trace(one_side: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """The exported forward and force graph must use the actual table kernels."""
    monkeypatch.setenv("DP_TRITON_INFER", "1")
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    desc = _descriptor(type_one_side=one_side)
    desc.enable_compression(0.8)
    model = DescrptDPA1.deserialize(desc.serialize()).to(env.DEVICE).eval()
    coord, types, nlist = _inputs()
    mapping = torch.arange(3, device=env.DEVICE)[None]
    graph = from_dense_quartet(coord, nlist, mapping, compact=False, with_csr=True)

    def forward(vec: torch.Tensor) -> torch.Tensor:
        g = dataclasses.replace(graph, edge_vec=vec)
        out, _ = model.call_graph(g, types.flatten())
        return torch.autograd.grad(out.sum(), vec)[0]

    traced = make_fx(forward)(graph.edge_vec.requires_grad_())
    targets = {str(node.target) for node in traced.graph.nodes}
    assert "dpa1_triton.concat_moment.default" in targets
    assert "dpa1_triton.concat_moment_grad.default" in targets
    monkeypatch.setenv("DP_TRITON_INFER", "0")
    torch.testing.assert_close(traced(graph.edge_vec), forward(graph.edge_vec))


@pytest.mark.parametrize(
    "option",
    [
        {"attn_layer": 1},
        {"lmax": 2},
        {"set_davg_zero": False},
        {"exclude_types": [(0, 1)]},
        {"resnet_dt": True},
        {"env_protection": 0.1},
    ],
)
def test_unsupported_concat(option: dict) -> None:
    desc = _descriptor(**option)
    with pytest.raises(RuntimeError, match="DPA1 concat compression requires"):
        desc.enable_compression(0.8)
    assert not desc.compress


@pytest.mark.parametrize(
    "enable,two_side", [(True, False), (False, True), (True, True)]
)
def test_apumd_concat_compression(enable: bool, two_side: bool) -> None:
    """Reject incompatible APUMD settings before building or restoring tables."""
    desc = _descriptor(apumd_enable=enable, apumd_two_side_strip=two_side)
    data = desc.serialize()
    restored = DescrptDPA1.deserialize(data).to(env.DEVICE).eval()
    with pytest.raises(RuntimeError, match="APUMD descriptor overrides"):
        restored.enable_compression(0.8)
    assert not restored.compress

    standard = _descriptor()
    standard.enable_compression(0.8)
    data["compress"] = standard.serialize()["compress"]
    with pytest.raises(RuntimeError, match="APUMD descriptor overrides"):
        DescrptDPA1.deserialize(data)


@pytest.mark.parametrize("extrapolate", [1, 3])
@pytest.mark.parametrize("one_side", [True, False])
def test_concat_knots(extrapolate: int, one_side: bool) -> None:
    """Both radial grids must match the original network at shared knots."""
    desc = _descriptor(precision="float64", type_one_side=one_side)
    desc.enable_compression(0.8, table_extrapolate=extrapolate)
    table = desc.compress_data[0]
    fine, h, coarse = desc.concat_grid
    split = fine * h
    end = split + (table.shape[1] - fine) * coarse
    s = table.new_tensor([0.0, h, split, end, end + h, 0.0], requires_grad=True)
    neighbor = torch.tensor([0, 1, 2, 1, 1, -1], device=s.device)
    center = torch.tensor([1, 0, 2, 2, 2, 1], device=s.device)
    rows = neighbor if one_side else _table_rows(neighbor, center, 3)
    y = lookup(s, rows, table, *desc.concat_grid)
    embedding = desc.type_embedding.call()
    inputs = [s[:4, None], embedding[neighbor[:4]]]
    if not one_side:
        inputs.append(embedding[center[:4]])
    direct = desc.se_atten.embeddings[0].call(torch.cat(inputs, dim=-1))
    torch.testing.assert_close(y[:4], direct, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(y[4], y[3])
    torch.testing.assert_close(y[5], torch.zeros_like(y[5]))
    (slope,) = torch.autograd.grad(y.sum(), s)
    (expected,) = torch.autograd.grad(direct.sum(), s)
    torch.testing.assert_close(slope, expected, atol=1e-9, rtol=1e-9)


def test_concat_pair_order_and_padding() -> None:
    """Check both ordered pairs and prevent invalid types aliasing valid rows."""
    neighbor = torch.tensor([1, 0, -1, 3, 1, 0])
    center = torch.tensor([0, 1, 1, 1, -1, 3])
    rows = _table_rows(neighbor, center, 3)
    torch.testing.assert_close(rows, torch.tensor([1, 3, -1, -1, -1, -1]))


def test_concat_table_count() -> None:
    """Reject one-sided coefficients in a two-sided descriptor archive."""
    single = _descriptor()
    single.enable_compression(0.8)
    data = _descriptor(type_one_side=False).serialize()
    data["compress"] = single.serialize()["compress"]
    with pytest.raises(ValueError, match="concat"):
        DescrptDPA1.deserialize(data)


def _batched_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exercise every tail of a 32-edge warp and two complete edge tiles."""
    atom = torch.arange(67, device=env.DEVICE)
    lattice = torch.stack((atom % 4, atom // 4 % 4, atom // 16), dim=1)
    xyz = 0.6 * lattice[None].to(torch.float64)
    offset = atom[1:]
    # Row i has exactly i neighbors. The same source can receive force
    # and per-atom virial contributions from several destination rows.
    rows = (atom[:, None] + offset) % atom.numel()
    rows = rows.masked_fill(offset > atom[:, None], -1)
    return xyz, atom[None] % 3, rows[None]


@pytest.mark.parametrize(
    "one_side,width,batched",
    [
        (True, 8, False),
        (False, 8, False),
        (False, 12, False),
        (False, 32, False),
        (True, 64, False),
        (False, 64, False),
        (True, 64, True),
        (False, 64, True),
    ],
)
def test_canonical_concat_energy_force(
    one_side: bool, width: int, batched: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the fused operator against the original network, including padding."""
    if not canonical.op_available() or not canonical._concat_op_available():
        pytest.skip("requires the canonical concat extension")
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    monkeypatch.setenv("DP_TRITON_INFER", "0")
    xyz, types, nlist = _batched_inputs() if batched else _inputs()
    desc = _descriptor(
        type_one_side=one_side,
        precision="float32",
        neuron=[width] * 3,
        sel=nlist.shape[-1],
    )
    fit = InvarFitting(
        "energy",
        3,
        desc.get_dim_out(),
        1,
        mixed_types=True,
        neuron=[32, 32, 32],
        precision="float32",
        resnet_dt=False,
        seed=2,
    ).to(env.DEVICE)
    model = EnergyModel(desc, fit, type_map=["O", "H", "Au"]).to(env.DEVICE).eval()
    if width == 64 and not batched:
        # One odd row and one empty row exercise the half-warp tail and
        # preserve the two active neighbors of the last center.
        nlist[0, 0, 1] = -1
        nlist[0, 1] = -1
    atype = types.flatten()
    mapping = torch.arange(atype.numel(), device=env.DEVICE)[None]
    graph = from_dense_quartet(xyz, nlist, mapping, compact=True, with_csr=True)
    assert graph.destination_row_ptr is not None
    assert torch.all(graph.edge_index[1, graph.edge_mask].diff() >= 0)
    graph = dataclasses.replace(graph, n_local=graph.n_node, destination_sorted=True)
    compact = canonical_graph_from_neighbor_graph(graph)
    result = model.forward_common_lower_graph(
        atype,
        graph.n_node,
        graph.n_node,
        graph.edge_index,
        graph.edge_vec,
        graph.edge_mask,
        graph.destination_order,
        graph.destination_row_ptr,
        graph.source_order,
        graph.source_row_ptr,
        destination_sorted=True,
        do_atomic_virial=True,
    )
    expected = model._translate_eager_call(result, atype, do_atomic_virial=True)
    desc.enable_compression(0.8)
    assert canonical.canonical_model_eligible(model)
    source = canonical_index_bytes(compact.source)
    placeholder = atype.new_zeros(2)
    for atomic in (False, True):
        actual = model.forward_lower_canonical_graph(
            atype,
            compact.n_node,
            compact.n_local,
            source,
            compact.edge_vec,
            compact.destination_row_ptr,
            compact.source_row_ptr,
            compact.source_order,
            do_atomic_virial=atomic,
        )
        # Without the source CSR, Kokkos may reserve edge storage by
        # candidate count. Guard rows are outside the destination offsets.
        # Even a trace with atomic outputs can serve an ordinary MD request.
        ordinary = model.forward_lower_canonical_graph(
            atype,
            compact.n_node,
            compact.n_local,
            torch.cat((source, source.new_zeros((2, source.shape[1])))),
            torch.cat((compact.edge_vec, compact.edge_vec.new_zeros((2, 3)))),
            compact.destination_row_ptr,
            placeholder,
            placeholder.clone(),
            do_atomic_virial=atomic,
        )
        for key in ("atom_energy", "energy", "force", "virial", "mask", "atom_virial"):
            if key == "atom_virial" and not atomic:
                continue
            torch.testing.assert_close(ordinary[key], actual[key], rtol=0, atol=0)
            if key == "mask":
                continue
            torch.testing.assert_close(
                actual[key], expected[key], rtol=3e-5, atol=3e-5, check_dtype=False
            )


@pytest.mark.parametrize("mode", ["concat", "strip"])
@pytest.mark.parametrize("one_side", [True, False])
def test_canonical_fitting_tiles(
    mode: str, one_side: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the paired tanh path against small tiles with a one-atom tail."""
    if not torch.cuda.is_available() or not canonical._concat_op_available():
        pytest.skip("requires the canonical concat CUDA extension")
    desc = _descriptor(
        type_one_side=one_side,
        precision="float32",
        neuron=[64] * 3,
        axis_neuron=4,
        tebd_dim=8,
        tebd_input_mode=mode,
    )
    assert desc.get_dim_out() == 264
    fit = InvarFitting(
        "energy",
        3,
        desc.get_dim_out(),
        1,
        mixed_types=True,
        neuron=[256] * 3,
        activation_function="tanh",
        precision="float32",
        resnet_dt=False,
        seed=2,
    ).to(env.DEVICE)
    model = EnergyModel(desc, fit, type_map=["O", "H", "Au"]).to(env.DEVICE).eval()
    desc.enable_compression(0.8)
    assert canonical.canonical_model_eligible(model)

    # Repeat the three-node system with varied edge lengths. This places
    # the last node in its own tile, with both its neighbors in another.
    copies = 2731
    xyz, types, nlist = _inputs()
    xyz = xyz.repeat(1, copies, 1)
    xyz[0, 1::3, 0] += torch.linspace(0, 0.3, copies, device=env.DEVICE)
    atype = types.flatten().repeat(copies)
    mapping = torch.arange(3 * copies, device=env.DEVICE)[None]
    offsets = (mapping - mapping % 3).unsqueeze(-1)
    nlist = nlist.repeat(1, copies, 1)
    nlist = torch.where(nlist >= 0, nlist + offsets, nlist)
    graph = from_dense_quartet(xyz, nlist, mapping, compact=True, with_csr=True)
    graph = dataclasses.replace(graph, n_local=graph.n_node, destination_sorted=True)
    compact = canonical_graph_from_neighbor_graph(graph)
    source = canonical_index_bytes(compact.source)
    # Force per-layer GEMMs regardless of the device's default route.
    fingerprint = torch.ops.deepmd.graph_fitting_energy_gradient_route_fingerprint(
        atype.get_device()
    )
    monkeypatch.setattr(canonical, "_ROUTE_TABLE", [0x52545431, *fingerprint, 1, -1])

    def evaluate(tile: int) -> dict[str, torch.Tensor]:
        monkeypatch.setenv("DP_NODE_TILE", str(tile))
        return model.forward_lower_canonical_graph(
            atype,
            compact.n_node,
            compact.n_local,
            source,
            compact.edge_vec,
            compact.destination_row_ptr,
            compact.source_row_ptr,
            compact.source_order,
            do_atomic_virial=True,
        )

    # Compare both settings on the same graph, including the last
    # one-node tile whose neighbors span a tile boundary.
    monkeypatch.setenv("DP_DPA1_CONCAT_PACK", "0")
    expected = evaluate(4096)
    same_tile = evaluate(8192)
    monkeypatch.setenv("DP_DPA1_CONCAT_PACK", "1")
    actual = evaluate(8192)
    assert torch.count_nonzero(expected["force"])
    for key in ("atom_energy", "energy", "force", "virial", "atom_virial"):
        torch.testing.assert_close(actual[key], same_tile[key], rtol=0, atol=0)
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", __file__]))
