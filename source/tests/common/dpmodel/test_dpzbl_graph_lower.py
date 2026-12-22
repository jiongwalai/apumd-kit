# SPDX-License-Identifier: LGPL-3.0-or-later
"""The graph lower of the DP+ZBL composition matches its dense lower."""

import numpy as np
import pytest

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
    from_dense_quartet,
)
from deepmd.dpmodel.utils.nlist import (
    extend_input_and_build_neighbor_list,
)

TYPE_MAP = ["a", "b"]
RCUT = 4.0
DP_SEL = [30, 30]
ZBL_SEL = [10, 10]


def _pair_table_file(path, rmin=0.5, dr=0.01, npts=361):
    """Table of a smooth repulsion, one column per pair of the two types.

    The table ends beyond the cutoff, so that the cutoff ends the pair
    interaction rather than the table.
    """
    rr = rmin + dr * np.arange(npts)
    tab = [rr]
    for ti in range(2):
        for tj in range(ti, 2):
            tab.append((1.0 + 0.5 * (ti + 1) * (tj + 2)) * np.exp(-rr / 0.3))
    np.savetxt(path, np.stack(tab, axis=1), fmt="%.8f")
    return str(path)


def _dp_model():
    ds = DescrptDPA1(rcut=RCUT, rcut_smth=0.5, sel=DP_SEL, ntypes=2, attn_layer=0)
    ft = InvarFitting("energy", 2, ds.get_dim_out(), 1, mixed_types=True)
    return DPAtomicModel(ds, ft, type_map=TYPE_MAP)


def _zbl_model(tab_file):
    zbl_model = PairTabAtomicModel(
        tab_file=tab_file, rcut=RCUT, sel=ZBL_SEL, type_map=TYPE_MAP
    )
    return DPZBLLinearEnergyAtomicModel(
        _dp_model(),
        zbl_model,
        sw_rmin=1.0,
        sw_rmax=2.0,
        type_map=TYPE_MAP,
    )


def _frame():
    """Three separated pairs: a close one, one inside the switch, a far one."""
    # the far pair lies inside the cutoff, beyond the switch
    coord = np.array(
        [
            [
                [0.0, 0.0, 0.0],
                [0.8, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [6.5, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [12.6, 0.0, 0.0],
            ]
        ]
    )
    atype = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
    return coord, atype


def _lower(atomic_model, coord, atype, sel):
    ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
        coord, atype, RCUT, sel, mixed_types=True, box=None
    )
    return (
        ext_coord,
        ext_atype,
        mapping,
        nlist,
        from_dense_quartet(ext_coord, nlist, mapping),
    )


def test_zbl_model_serves_the_graph_lower(tmp_path):
    tab_file = _pair_table_file(tmp_path / "table.txt")
    am = _zbl_model(tab_file)
    assert am.uses_graph_lower()
    # the switched sum is not a plain sum: no fused pipeline evaluates it
    assert am.fused_decomposition() is None
    tm = PairTabAtomicModel(
        tab_file=tab_file, rcut=RCUT, sel=ZBL_SEL, type_map=TYPE_MAP
    )
    assert tm.uses_graph_lower()
    # the learned sibling of a composition decides the dtype of the edges
    assert tm.graph_edge_dtype() == "float32"
    assert tm.supports_canonical_graph()


def test_zbl_attention_retains_dense_neighbor_slots(tmp_path):
    """A switched attention model must match its dense neighbor-list export."""
    table = _pair_table_file(tmp_path / "table.txt")
    ds = DescrptDPA1(rcut=RCUT, rcut_smth=0.5, sel=DP_SEL, ntypes=2, attn_layer=1)
    ft = InvarFitting("energy", 2, ds.get_dim_out(), 1, mixed_types=True)
    dp = DPAtomicModel(ds, ft, type_map=TYPE_MAP)
    pair = PairTabAtomicModel(tab_file=table, rcut=RCUT, sel=ZBL_SEL, type_map=TYPE_MAP)
    am = DPZBLLinearEnergyAtomicModel(
        dp, pair, sw_rmin=1.0, sw_rmax=2.0, type_map=TYPE_MAP
    )
    assert dp.uses_graph_lower()
    assert pair.uses_graph_lower()
    assert not am.uses_graph_lower()


def test_pair_tab_graph_matches_dense(tmp_path):
    tab_file = _pair_table_file(tmp_path / "table.txt")
    tm = PairTabAtomicModel(
        tab_file=tab_file, rcut=RCUT, sel=ZBL_SEL, type_map=TYPE_MAP
    )
    coord, atype = _frame()
    ext_coord, ext_atype, mapping, nlist, ng = _lower(tm, coord, atype, ZBL_SEL)
    dense = tm.forward_atomic(ext_coord, ext_atype, nlist, mapping=mapping)
    graph = tm.forward_atomic_graph(ng, atype.reshape(-1))
    assert graph["energy"].shape == (6, 1)
    assert np.abs(dense["energy"]).max() > 1e-3
    np.testing.assert_allclose(
        graph["energy"],
        dense["energy"].reshape(6, 1),
        rtol=1e-12,
        atol=1e-12,
    )


def test_zbl_graph_matches_dense(tmp_path):
    am = _zbl_model(_pair_table_file(tmp_path / "table.txt"))
    coord, atype = _frame()
    # the dense lower of the composition: one neighbor list of the widest child
    ext_coord, ext_atype, mapping, nlist, ng = _lower(
        am, coord, atype, [max(am.get_sel())]
    )
    dense = am.forward_common_atomic(ext_coord, ext_atype, nlist, mapping=mapping)
    graph = am.forward_common_atomic_graph(ng, atype.reshape(-1))
    np.testing.assert_allclose(
        graph["energy"],
        dense["energy"].reshape(6, 1),
        rtol=1e-12,
        atol=1e-12,
    )
    # the switch is exercised: the close pair is ZBL, the far pair is DP
    zbl = np.asarray(am.zbl_weight).reshape(-1)
    assert zbl[0] == pytest.approx(1.0, abs=1e-12)
    assert 0.0 < zbl[2] < 1.0
    assert zbl[4] == pytest.approx(0.0, abs=1e-12)


def test_zbl_graph_weight_matches_dense(tmp_path):
    am = _zbl_model(_pair_table_file(tmp_path / "table.txt"))
    coord, atype = _frame()
    ext_coord, ext_atype, mapping, nlist, ng = _lower(
        am, coord, atype, [max(am.get_sel())]
    )
    nsels = [model.get_nsel() for model in am.models]
    nlists_ = [nlist[:, :, : nsels[0]], nlist[:, :, nsels[0] :]]
    dp_w, zbl_w = am._compute_weight(ext_coord, ext_atype, nlists_)
    graph_zbl_w = am._compute_weight_graph(ng, atype.reshape(-1))[1]
    np.testing.assert_allclose(
        np.asarray(graph_zbl_w).reshape(1, 6, 1),
        np.asarray(zbl_w),
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.asarray(dp_w).shape == (1, 6, 1)
