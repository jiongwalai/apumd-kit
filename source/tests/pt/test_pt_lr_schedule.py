# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests of the learning rate schedules of the PT trainer.

The schedules themselves only depend on numpy; the schema test is skipped when
the ``deepmd`` package cannot be imported (it requires the compiled library).
"""

import numpy as np
import pytest

from deepmd.dpmodel.utils.learning_rate import (
    LearningRateCosine,
    LearningRateExp,
    LearningRateWSD,
)
import itertools

# learning rate of the tanh_wsd_auto2048 archive, see
# _data/eight_exp_meta/tanh_wsd_auto2048
WSD_ARCHIVE = {
    "start_lr": 5e-3,
    "stop_lr": 1e-6,
    "num_steps": 13800,
    "warmup_ratio": 0.003,
    "warmup_start_factor": 0.2,
    "decay_phase_ratio": 0.65,
}
# step label printed by lcurve.out and the printed learning rate per step
WSD_ARCHIVE_PRINTED_LR = [
    (1, "1.0e-03"),
    (100, "5.0e-03"),
    (4800, "5.0e-03"),
    (4900, "5.0e-03"),
    (5000, "5.0e-03"),
    (6000, "4.8e-03"),
    (8000, "3.6e-03"),
    (10000, "1.9e-03"),
    (12000, "4.8e-04"),
    (13700, "2.6e-06"),
    (13800, "1.0e-06"),
]


def archive_wsd() -> LearningRateWSD:
    return LearningRateWSD(**WSD_ARCHIVE, decay_type="cosine")


def wsd_reference(step: int) -> float:
    """Closed form of the archived warmup-stable-decay schedule."""
    total = WSD_ARCHIVE["num_steps"]
    start = WSD_ARCHIVE["start_lr"]
    stop = WSD_ARCHIVE["stop_lr"]
    factor = WSD_ARCHIVE["warmup_start_factor"]
    warmup = int(WSD_ARCHIVE["warmup_ratio"] * total)
    decay = WSD_ARCHIVE["num_steps"] - warmup
    decay_steps = min(max(1, int(WSD_ARCHIVE["decay_phase_ratio"] * total)), decay)
    stable = decay - decay_steps
    if warmup and step < warmup:
        return start * factor + (start - start * factor) * step / warmup
    step -= warmup
    if step < stable:
        return start
    if step >= decay:
        return stop
    progress = (step - stable) / decay_steps
    return stop + (start - stop) * 0.5 * (1.0 + np.cos(np.pi * progress))


def legacy_exp_reference(
    start_lr: float, stop_lr: float, decay_steps: int, stop_steps: int, step: int
) -> float:
    """The exponential schedule of the PT trainer before warmup was shared."""
    default_ds = 100 if stop_steps // 10 > 100 else stop_steps // 100 + 1
    if decay_steps >= stop_steps:
        decay_steps = default_ds
    decay_rate = np.exp(np.log(stop_lr / start_lr) / (stop_steps / decay_steps))
    # ``np.power`` (not ``**``): the two can differ by one ulp on some numpy
    # versions, and the legacy implementation used ``np.power``.
    return max(start_lr * np.power(decay_rate, step // decay_steps), stop_lr)


def test_wsd_archive_printed_lr() -> None:
    lr = archive_wsd()
    assert lr.warmup_steps == 41
    assert lr.decay_phase_steps == 8970
    assert lr.stable_steps == 4789
    # the first step starts from warmup_start_factor * start_lr, i.e. 1e-3
    assert lr.value(0) == pytest.approx(1e-3, rel=1e-12)
    for step, expected in WSD_ARCHIVE_PRINTED_LR:
        assert f"{lr.value(step - 1):.1e}" == expected


def test_wsd_archive_analytic() -> None:
    lr = archive_wsd()
    steps = [
        0,
        1,
        20,
        40,
        41,
        42,
        4789,
        4830,
        4831,
        5000,
        9000,
        12000,
        13798,
        13799,
    ]
    for step in steps:
        assert lr.value(step) == pytest.approx(wsd_reference(step), rel=1e-12)
    # the learning rate is kept at stop_lr after the last step
    assert lr.value(WSD_ARCHIVE["num_steps"] + 10) == pytest.approx(1e-6, rel=1e-12)


@pytest.mark.parametrize("decay_type", ["cosine", "linear", "inverse_linear"])
def test_wsd_decay_types(decay_type: str) -> None:
    start_lr, stop_lr, num_steps = 1e-3, 1e-6, 1000
    lr = LearningRateWSD(
        start_lr=start_lr,
        stop_lr=stop_lr,
        num_steps=num_steps,
        warmup_ratio=0.0,
        warmup_start_factor=0.0,
        decay_phase_ratio=0.5,
        decay_type=decay_type,
    )
    assert lr.value(0) == pytest.approx(start_lr, rel=1e-12)
    assert lr.value(499) == pytest.approx(start_lr, rel=1e-12)
    assert stop_lr <= lr.value(num_steps - 1) <= 5 * stop_lr
    assert lr.value(num_steps) == pytest.approx(stop_lr, rel=1e-12)
    values = [lr.value(step) for step in range(num_steps + 1)]
    assert all(before >= after for before, after in itertools.pairwise(values))


def test_wsd_no_warmup() -> None:
    lr = LearningRateWSD(
        start_lr=1e-3,
        stop_lr=1e-5,
        num_steps=100,
        warmup_ratio=0.0,
        warmup_start_factor=0.0,
        decay_phase_ratio=0.5,
    )
    assert lr.warmup_steps == 0
    assert lr.warmup_start_lr == 0.0
    assert lr.value(0) == 1e-3


def test_wsd_decay_phase_clamped_to_one_step() -> None:
    lr = LearningRateWSD(
        start_lr=1e-3,
        stop_lr=1e-5,
        num_steps=100,
        warmup_ratio=0.0,
        decay_phase_ratio=0.001,
    )
    assert lr.decay_phase_steps == 1
    assert lr.stable_steps == 99
    assert lr.value(98) == 1e-3
    assert lr.value(99) == 1e-3
    assert lr.value(100) == 1e-5


def test_wsd_decay_phase_ratio_one() -> None:
    lr = LearningRateWSD(
        start_lr=1e-3,
        stop_lr=1e-5,
        num_steps=100,
        warmup_ratio=0.1,
        decay_phase_ratio=1.0,
    )
    assert lr.warmup_steps == 10
    assert lr.decay_num_steps == 90
    assert lr.decay_phase_steps == 90
    assert lr.stable_steps == 0
    assert lr.value(10) == pytest.approx(1e-3, rel=1e-12)
    assert lr.value(100) == pytest.approx(1e-5, rel=1e-12)


def test_wsd_warmup_start_factor() -> None:
    lr = LearningRateWSD(
        start_lr=1e-3,
        stop_lr=1e-6,
        num_steps=1000,
        warmup_ratio=0.01,
        warmup_start_factor=0.0,
        decay_phase_ratio=0.5,
    )
    assert lr.warmup_steps == 10
    assert lr.value(0) == 0.0
    assert lr.value(5) == pytest.approx(5e-4, rel=1e-12)
    assert lr.value(10) == pytest.approx(1e-3, rel=1e-12)


def test_wsd_stop_lr_larger_than_start_lr() -> None:
    lr = LearningRateWSD(
        start_lr=1e-4,
        stop_lr=1e-3,
        num_steps=200,
        warmup_ratio=0.0,
        decay_phase_ratio=0.5,
        decay_type="linear",
    )
    assert lr.value(0) == pytest.approx(1e-4, rel=1e-12)
    assert lr.value(100) == pytest.approx(1e-4, rel=1e-12)
    # linear decay: tau = (199 - 100) / 100 = 0.99 one step before the end
    assert lr.value(199) == pytest.approx(1e-4 + 0.99 * (1e-3 - 1e-4), rel=1e-9)
    assert lr.value(200) == pytest.approx(1e-3, rel=1e-12)
    values = [lr.value(step) for step in range(201)]
    assert all(before <= after for before, after in itertools.pairwise(values))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"decay_phase_ratio": 0.0},
        {"decay_phase_ratio": 1.5},
        {"decay_type": "bogus"},
        {"warmup_ratio": 1.0},
        {"warmup_steps": 100},
        {"warmup_steps": 1, "warmup_ratio": 0.1},
        {"stop_lr": 0.0},
        {"start_lr": 0.0},
    ],
)
def test_wsd_invalid_arguments(kwargs: dict) -> None:
    params = {
        "start_lr": 1e-3,
        "stop_lr": 1e-5,
        "num_steps": 100,
        "warmup_ratio": 0.0,
        "decay_phase_ratio": 0.5,
    }
    params.update(kwargs)
    with pytest.raises(ValueError):
        LearningRateWSD(**params)


def test_wsd_zero_steps() -> None:
    with pytest.raises(ValueError):
        LearningRateWSD(start_lr=1e-3, stop_lr=1e-5, num_steps=-1)


def test_cosine_schedule() -> None:
    start_lr, stop_lr, num_steps = 1e-3, 1e-8, 1000
    lr = LearningRateCosine(start_lr=start_lr, stop_lr=stop_lr, num_steps=num_steps)
    assert lr.value(0) == pytest.approx(start_lr, rel=1e-12)
    assert lr.value(num_steps) == pytest.approx(stop_lr, rel=1e-12)
    for step in (1, 250, 500, 750, 999):
        progress = step / num_steps
        expected = stop_lr + (start_lr - stop_lr) * 0.5 * (
            1.0 + np.cos(np.pi * progress)
        )
        assert lr.value(step) == pytest.approx(expected, rel=1e-12)
    values = [lr.value(step) for step in range(num_steps + 1)]
    assert all(before >= after for before, after in itertools.pairwise(values))


def test_cosine_schedule_with_warmup() -> None:
    lr = LearningRateCosine(
        start_lr=1e-3,
        stop_lr=1e-8,
        num_steps=1000,
        warmup_ratio=0.01,
        warmup_start_factor=0.2,
    )
    assert lr.warmup_steps == 10
    assert lr.value(0) == pytest.approx(2e-4, rel=1e-12)
    assert lr.value(10) == pytest.approx(1e-3, rel=1e-12)
    assert lr.value(1000) == pytest.approx(1e-8, rel=1e-12)


def test_exp_legacy_matches_old_schedule() -> None:
    for start_lr, stop_lr in ((1e-3, 3.51e-8), (5e-3, 1e-6)):
        for decay_steps in (400, 1000, 5000, 20000):
            for num_steps in (500, 13800, 100000):
                lr = LearningRateExp(
                    start_lr=start_lr,
                    stop_lr=stop_lr,
                    num_steps=num_steps,
                    decay_steps=decay_steps,
                )
                for step in range(0, num_steps, num_steps // 97):
                    assert lr.value(step) == legacy_exp_reference(
                        start_lr, stop_lr, decay_steps, num_steps, step
                    )


def test_exp_legacy_warmup_is_folded() -> None:
    start_lr, stop_lr, decay_steps = 1e-3, 1e-6, 1000
    num_steps, warmup_steps = 13800, 41
    warm = LearningRateExp(
        start_lr=start_lr,
        stop_lr=stop_lr,
        num_steps=num_steps,
        decay_steps=decay_steps,
        warmup_steps=warmup_steps,
    )
    plain = LearningRateExp(
        start_lr=start_lr,
        stop_lr=stop_lr,
        num_steps=num_steps - warmup_steps,
        decay_steps=decay_steps,
    )
    assert warm.warmup_steps == warmup_steps
    assert warm.decay_num_steps == num_steps - warmup_steps
    for step in range(warmup_steps):
        assert warm.value(step) == start_lr * (step / warmup_steps)
    for step in (warmup_steps, warmup_steps + 1, 5000, num_steps - 1):
        assert warm.value(step) == plain.value(step - warmup_steps)


def test_exp_smooth_differs_from_stepped() -> None:
    start_lr, stop_lr, decay_steps, num_steps = 1e-3, 1e-6, 1000, 13800
    stepped = LearningRateExp(
        start_lr=start_lr,
        stop_lr=stop_lr,
        num_steps=num_steps,
        decay_steps=decay_steps,
    )
    smooth = LearningRateExp(
        start_lr=start_lr,
        stop_lr=stop_lr,
        num_steps=num_steps,
        decay_steps=decay_steps,
        smooth=True,
    )
    # the stepped schedule is only updated every decay_steps steps
    assert stepped.value(1500) == stepped.value(1000)
    assert smooth.value(1500) < stepped.value(1500)
    # both schedules agree at the steps which are multiples of decay_steps
    for factor in (1, 2, 5, 13):
        assert smooth.value(factor * decay_steps) == stepped.value(factor * decay_steps)
    for step in range(num_steps):
        assert stop_lr <= smooth.value(step) <= start_lr


def test_argcheck_learning_rate_variants() -> None:
    argcheck = pytest.importorskip(
        "deepmd.utils.argcheck", reason="deepmd is not built in this environment"
    )
    from dargs.dargs import (
        ArgumentKeyError,
        ArgumentValueError,
    )

    variant = argcheck.learning_rate_variant_type_args()
    assert {"exp", "wsd", "cosine"} <= set(variant.choice_dict)

    # the wsd variant only carries the two wsd-specific knobs; start/stop lr
    # and the warmup arguments live in the common block of learning_rate
    wsd_defaults = {
        name: arg.default for name, arg in variant.choice_dict["wsd"].sub_fields.items()
    }
    assert wsd_defaults == {"decay_phase_ratio": 0.1, "decay_type": "inverse_linear"}

    # the exp variant keeps its own defaults
    exp_defaults = {
        name: arg.default for name, arg in variant.choice_dict["exp"].sub_fields.items()
    }
    assert exp_defaults["decay_steps"] == 5000
    assert exp_defaults["decay_rate"] is None
    assert exp_defaults["smooth"] is False

    # common defaults shared by every variant
    common = {
        name: arg.default
        for name, arg in argcheck.learning_rate_args().sub_fields.items()
    }
    assert common["warmup_start_factor"] == 0.0

    # archive parameters still validate against the master schema
    arg = argcheck.learning_rate_args()
    wsd_input = {key: value for key, value in WSD_ARCHIVE.items() if key != "num_steps"}
    wsd_input.update(type="wsd", decay_type="cosine")
    arg.check_value(dict(wsd_input), strict=True)
    with pytest.raises(ArgumentKeyError):
        arg.check_value(dict(wsd_input, unknown_key=1), strict=True)
    with pytest.raises(ArgumentValueError):
        arg.check_value({"type": "bogus"}, strict=True)
