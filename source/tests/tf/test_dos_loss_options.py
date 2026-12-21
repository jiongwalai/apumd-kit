# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest

from deepmd.tf.env import (
    GLOBAL_TF_FLOAT_PRECISION,
    tf,
)
from deepmd.tf.loss import (
    DOSLoss,
)


@pytest.mark.parametrize(
    ("term", "name", "expected"),
    [
        ("dos", "l2_dos_loss", 8.5),
        ("ados", "l2_atom_dos_loss", 4.5),
        ("acdf", "l2_atom_cdf_loss", 9.75),
    ],
)
def test_single_dos_loss_term(term: str, name: str, expected: float) -> None:
    """Only the selected DOS component contributes to the loss and summaries."""
    prefs = {
        f"{stage}_pref_{key}": float(key == term)
        for stage in ("start", "limit")
        for key in ("dos", "cdf", "ados", "acdf")
    }
    with tf.Graph().as_default(), tf.Session() as sess:
        loss = DOSLoss(starter_learning_rate=1.0, numb_dos=2, **prefs)
        dos = tf.constant([3.0, 5.0], dtype=tf.float64)
        atom_dos = tf.constant([1.0, 2.0, 2.0, 3.0], dtype=GLOBAL_TF_FLOAT_PRECISION)
        total, terms = loss.build(
            tf.constant(1.0),
            tf.constant([2, 2, 2]),
            {"dos": tf.zeros_like(dos), "atom_dos": tf.zeros_like(atom_dos)},
            {"dos": dos, "atom_dos": atom_dos, "find_dos": 1.0, "find_atom_dos": 1.0},
            suffix=term,
        )
        assert set(terms) == {name}
        assert sess.run(total) == pytest.approx(expected)
        assert len(tf.get_collection(tf.GraphKeys.SUMMARIES)) == 2
