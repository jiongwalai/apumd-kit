# SPDX-License-Identifier: LGPL-3.0-or-later
"""The freeze-time tuner of the fitting routes of compressed DPA1.

The tuner hands the table that the measurement of
:mod:`deepmd.kernels.cuda.fitting_routes` returns to the two holders that a
trace of the canonical chain reads: ``dpa1.canonical``, for the
``dpa1_canonical_energy_force`` call of the fused DPA1 operator and of the
DP+ZBL composition, and ``graph_fitting``, for its route-selecting entry
point. The measurement and its kernels are covered by the kernel tests; a
stand-in replaces the measurement here, so the tests need no fused shape on
the device.
"""

import types

import pytest
import torch

from deepmd.kernels.cuda import fitting_routes as measurement
from deepmd.kernels.cuda import graph_fitting
from deepmd.kernels.cuda.dpa1 import canonical as dpa1_canonical
from deepmd.kernels.cuda.graph_fitting import fitting_operator_arguments
from deepmd.pt_expt.kernels import fitting_routes
from deepmd.pt_expt.model import get_model
from deepmd.pt_expt.model.graph_lower import canonical_lower_evaluator

from .test_dpa1_zbl_switch import RCUT, SMIN_ALPHA, SW_RMAX, SW_RMIN, TYPE_MAP
from .test_dpa1_zbl_switch import _pair_table_file

FINGERPRINT = tuple(range(11))
#: One interval that departs from the rules, then one that takes them.
TABLE = (0x52545431, *FINGERPRINT, 2, 207, 4, 0)

# The tuner makes the device of the freeze current, as its measurement needs.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)


def _model(tab_file, zbl=False, activation="tanh"):
    """A DPA1 model of the pt_expt backend with or without the tabulated part.

    The fitting net has two hidden layers without a layer timestep, as the
    fused fitting operator needs, and the model is in float32, as the
    canonical export casts it before the freeze tunes it.
    """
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
        "fitting_net": {
            "type": "ener",
            "neuron": [16, 16],
            "resnet_dt": False,
            "activation_function": activation,
            "seed": 20261207,
        },
    }
    if zbl:
        config.update(
            use_srtab=tab_file,
            smin_alpha=SMIN_ALPHA,
            sw_rmin=SW_RMIN,
            sw_rmax=SW_RMAX,
        )
    return get_model(config).float()


def _key(fitting) -> tuple:
    """The key of a fitting network in the tables, as the tuner builds it."""
    network = fitting_operator_arguments(fitting)
    return (
        int(network.weights[0].shape[0]),
        tuple(int(weight.shape[1]) for weight in network.weights),
        tuple(int(residual) for residual in network.residuals),
        int(network.activation),
    )


@pytest.fixture
def tune(tmp_path, monkeypatch):
    """Tune a model whose learned part the fused DPA1 operator serves.

    The fixture patches everything past the decision of the tuner: the
    eligibility of the learned part, the fingerprint of the device and the
    measurement, which answers :data:`TABLE` and records its arguments. It
    returns a function that tunes one model and returns what the measurement
    was asked.
    """
    table = str(_pair_table_file(tmp_path / "table.txt"))
    plain = _model(table)
    composition = _model(table, zbl=True)
    # Uncompressed, both are refused by the fused operators.
    assert canonical_lower_evaluator(plain) is None
    assert canonical_lower_evaluator(composition) is None
    asked = []

    def measure(network, bias, *, ntypes, max_nodes):
        asked.append(
            (
                tuple(tuple(weight.shape) for weight in network.weights),
                tuple(bias.shape),
                ntypes,
                max_nodes,
            )
        )
        return list(TABLE)

    def learned_parts_only(candidate):
        # The fused DPA1 operator answers for a learned descriptor-fitting
        # part alone; a composition has neither.
        atomic = getattr(candidate, "atomic_model", None)
        return hasattr(atomic, "descriptor") and hasattr(atomic, "fitting_net")

    monkeypatch.setattr(dpa1_canonical, "canonical_model_eligible", learned_parts_only)
    monkeypatch.setattr(measurement, "tune_fitting_routes", measure)
    monkeypatch.setattr(measurement, "_route_ops", lambda: ("operator",) * 5)
    monkeypatch.setattr(fitting_routes, "_ROUTE_TABLES", {})
    monkeypatch.setattr(fitting_routes, "_FINGERPRINTS", {0: FINGERPRINT})
    monkeypatch.setattr(dpa1_canonical, "_ROUTE_TABLE", None)
    monkeypatch.setattr(graph_fitting, "_ROUTE_TABLE", None)
    monkeypatch.delenv("DP_FITTING_ROUTE_TABLE", raising=False)

    def run(model):
        asked.clear()
        fitting_routes.tune_dpa1_fitting_routes(model, 0, torch.device("cuda"))
        return list(asked)

    run.plain = plain
    run.composition = composition
    run.table_file = table
    return run


def test_the_tuner_measures_the_network_of_the_operator(tune):
    """The measurement gets the fitting network of the learned part."""
    assert canonical_lower_evaluator(tune.plain) == "dpa1"
    (asked,) = tune(tune.plain)
    weights, bias, ntypes, max_nodes = asked
    # The hidden layers of the fitting net, [16, 16] over the descriptor.
    assert [shape[1] for shape in weights] == [16, 16]
    assert weights[1] == (16, 16) and weights[0][0] > 0
    assert bias == (2,) and ntypes == 2
    assert max_nodes > 0


def test_the_tanh4_activation_of_apumd_models_is_measured(tune):
    """The network is read as the canonical chain reads it.

    The eligibility of the fused operator of DPA4C refuses the tanh4
    activation; that of the canonical DPA1 chain, through which the frozen
    program evaluates the network, admits it.
    """
    model = _model(tune.table_file, activation="tanh4")
    assert fitting_routes.network_key(model.atomic_model.fitting_net) is None
    assert canonical_lower_evaluator(model) == "dpa1"
    (asked,) = tune(model)
    assert [shape[1] for shape in asked[0]] == [16, 16]
    assert dpa1_canonical._fitting_route_table() == list(TABLE)


def test_the_tuner_hands_the_table_to_both_holders(tune):
    """dpa1.canonical and graph_fitting hold the measured table after tuning."""
    tune(tune.plain)
    assert dpa1_canonical._fitting_route_table() == list(TABLE)
    assert graph_fitting.fitting_route_table() == list(TABLE)


def test_a_network_is_measured_once_a_process(tune, monkeypatch):
    """A second export of the network installs the table measured before."""
    tune(tune.plain)
    key = _key(tune.plain.atomic_model.fitting_net)
    assert fitting_routes._ROUTE_TABLES == {(FINGERPRINT, key): tuple(TABLE)}
    # A later export finds the holder cleared, as a new process would.
    monkeypatch.setattr(dpa1_canonical, "_ROUTE_TABLE", None)
    assert tune(tune.plain) == []
    assert dpa1_canonical._fitting_route_table() == list(TABLE)


def test_the_zbl_composition_shares_the_table(tune):
    """The DP+ZBL composition takes the table of its learned child."""
    assert canonical_lower_evaluator(tune.composition) == "dpa1_zbl"
    (asked,) = tune(tune.composition)
    assert [shape[1] for shape in asked[0]] == [16, 16]
    assert dpa1_canonical._fitting_route_table() == list(TABLE)
    assert graph_fitting.fitting_route_table() == list(TABLE)


def test_a_model_of_another_evaluator_is_left_alone(tune, monkeypatch):
    """Nothing is measured or installed for a model the fused operator refuses."""
    monkeypatch.setattr(
        dpa1_canonical, "canonical_model_eligible", lambda candidate: False
    )
    assert canonical_lower_evaluator(tune.plain) is None
    assert tune(tune.plain) == []
    assert dpa1_canonical._ROUTE_TABLE is None
    assert graph_fitting._ROUTE_TABLE is None


def test_a_network_of_a_layer_timestep_is_left_alone(tune):
    """A network the fused fitting operator cannot reproduce is not measured."""
    for layer in tune.plain.atomic_model.fitting_net.nets[0].layers:
        layer.idt = torch.nn.Parameter(torch.ones(layer.w.shape[1]))
    assert tune(tune.plain) == []
    assert dpa1_canonical._ROUTE_TABLE is None


def test_a_table_of_the_environment_is_kept(tune, monkeypatch, tmp_path):
    """A table named by DP_FITTING_ROUTE_TABLE is the choice of the deployment."""
    path = tmp_path / "routes.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    monkeypatch.setenv("DP_FITTING_ROUTE_TABLE", str(path))
    assert tune(tune.plain) == []
    assert dpa1_canonical._ROUTE_TABLE is None
    assert dpa1_canonical._fitting_route_table() == [1, 2, 3]


def test_an_empty_measurement_leaves_the_rules(tune, monkeypatch):
    """A measurement that finds no departure installs no route."""
    monkeypatch.setattr(measurement, "tune_fitting_routes", lambda *a, **k: [])
    tune(tune.plain)
    assert dpa1_canonical._fitting_route_table() == [0]
    assert graph_fitting.fitting_route_table() == []
    assert fitting_routes._ROUTE_TABLES == {}


def test_the_measurement_takes_the_fastest_route_of_a_band(monkeypatch):
    """Of the routes that beat the rules over a band, the fastest takes it.

    The queries, the captures and the timings are answered here: the rules
    route every run to the per-layer kernels, three shapes run everywhere,
    and the times of the routes at both ends of the first band and at the
    upper end of the second and of the last band are those of a small system
    on a V100. In the first band every shape beats the rules at both ends and
    the second is the fastest; in the second band the rules are faster than
    the first shape and the third shape is the fastest; in the last band no
    shape beats them by the tie.
    """
    times = {
        1: {-1: 0.075, 11: 0.068, 22: 0.050, 33: 0.058},
        640: {-1: 0.080, 11: 0.070, 22: 0.053, 33: 0.060},
        1280: {-1: 0.090, 11: 0.095, 22: 0.080, 33: 0.070},
        131072: {-1: 0.100, 11: 0.102, 22: 0.0995, 33: 0.104},
    }
    sample = {}

    def capture(network, bias, ntypes, nodes, route, fingerprint):
        sample["nodes"] = nodes
        return None, None

    monkeypatch.setattr(
        measurement,
        "_route_ops",
        lambda: (
            lambda device: [7] * 11,
            lambda device, width, nodes: [11, 22, 33],
            lambda device, width, din, max_nodes: [640, 1280, max_nodes],
            lambda ws, nodes: -1,
            None,
        ),
    )
    monkeypatch.setattr(measurement, "_capture_route", capture)
    monkeypatch.setattr(
        measurement,
        "_time_routes",
        lambda graphs, rounds: {
            route: times[sample["nodes"]][route] for route in graphs
        },
    )
    # The measurement reads the shapes of the hidden weights alone.
    network = types.SimpleNamespace(
        weights=[
            torch.empty(136, 128),
            torch.empty(128, 128),
            torch.empty(128, 128),
        ]
    )
    table = measurement.tune_fitting_routes(
        network, torch.zeros(4, dtype=torch.float64), max_nodes=131072
    )
    assert table == [0x52545431, *[7] * 11, 3, 640, 1280, 22, 33, -1]


def test_a_gain_within_the_noise_of_the_board_keeps_the_rules(monkeypatch):
    """A shape a few per cent faster than the rules is not a departure.

    For a width-256 network on a V100, a small panel measured 3.7 %
    faster than the per-layer kernels at
    the upper end of the first band, and 10 % slower at its lower end, and
    the package frozen with it ran 16 % slower than the rules in the
    LAMMPS step of 207 atoms. The first band stays with the rules; the second
    band, where the shape wins by a margin, takes it.
    """
    times = {
        1: {-1: 0.100, 11: 0.110},
        640: {-1: 0.136, 11: 0.131},
        1280: {-1: 0.150, 11: 0.120},
        131072: {-1: 0.200, 11: 0.210},
    }
    nodes = []

    def capture(network, bias, ntypes, count, route, fingerprint):
        nodes.append(count)
        return None, None

    monkeypatch.setattr(
        measurement,
        "_route_ops",
        lambda: (
            lambda device: [7] * 11,
            lambda device, width, count: [11],
            lambda device, width, din, max_nodes: [640, 1280, max_nodes],
            lambda ws, count: -1,
            None,
        ),
    )
    monkeypatch.setattr(measurement, "_capture_route", capture)
    monkeypatch.setattr(
        measurement,
        "_time_routes",
        lambda graphs, rounds: {route: times[nodes[-1]][route] for route in graphs},
    )
    network = types.SimpleNamespace(weights=[torch.empty(264, 256)])
    table = measurement.tune_fitting_routes(
        network, torch.zeros(4, dtype=torch.float64), max_nodes=131072
    )
    assert nodes[:1] == [1]
    assert table == [0x52545431, *[7] * 11, 3, 640, 1280, -1, 11, -1]
