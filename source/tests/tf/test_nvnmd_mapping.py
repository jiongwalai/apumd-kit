# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check isolation and numerical contracts at NVNMD table boundaries."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import pytest

from deepmd.tf.env import (
    tf,
)
from deepmd.tf.nvnmd.entrypoints import (
    train,
)
from deepmd.tf.nvnmd.utils.config import (
    NvnmdConfig,
)
from deepmd.tf.nvnmd.utils.fio import (
    FioDic,
    FioJsonDic,
    FioNpyDic,
)
from deepmd.tf.nvnmd.utils.network import (
    matmul3_qq,
)


@pytest.mark.parametrize(
    ("loader", "name"),
    [
        (FioDic(), "missing.json"),
        (FioDic(), "missing.npy"),
        (FioJsonDic(), "missing.json"),
        (FioNpyDic(), "missing.npy"),
    ],
)
def test_missing_input_uses_a_fresh_dictionary(
    loader: FioDic | FioJsonDic | FioNpyDic, name: str, tmp_path: Path
) -> None:
    path = str(tmp_path / name)
    first = loader.load(path)
    first["nvnmd"] = {"enable": True}
    assert loader.load(path) == {}
    assert loader.load(path, first) == first


def test_qnn_normalization_preserves_cnn_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = NvnmdConfig({})
    cfg.init_config_by_version(0, 128)
    monkeypatch.setattr(train, "nvnmd_cfg", cfg)
    cnn = {"training": {"disp_file": "loss.out", "save_ckpt": "model.ckpt"}}
    original = deepcopy(cnn)
    qnn = train.normalized_input_qnn(cnn, "qnn", "config.npy", "weight.npy", "map.npy")
    assert cnn == original
    assert Path(qnn["training"]["save_ckpt"]) == Path("qnn/model.ckpt")
    assert qnn["nvnmd"]["quantize_descriptor"]


@pytest.mark.parametrize("version", [0, 1])
def test_neighbor_limit_without_site_exit(
    version: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neighbor overflow must keep the same exit status without site helpers."""
    cfg = NvnmdConfig({})
    cfg.init_config_by_version(version, 128)
    dscp = cfg.config["dscp"]
    dscp["sel"] = [60, 129] if version == 0 else 129
    monkeypatch.delattr("builtins.exit", raising=False)
    with pytest.raises(SystemExit) as exc:
        cfg.init_dscp(dscp)
    assert exc.value.code == 1


def test_unknown_table_version_rejected() -> None:
    cfg = NvnmdConfig({})
    with pytest.raises(ValueError, match="Unsupported NVNMD version"):
        cfg.init_config_by_version(2, 128)


@pytest.mark.parametrize(("nbit", "expected"), [(-1, 0.09375), (2, -0.25)])
def test_matmul3_quantizes_each_product(nbit: int, expected: float) -> None:
    """A negative sentinel bypasses flooring before the reduction."""
    with tf.Graph().as_default(), tf.Session() as session:
        lhs = tf.constant([[[0.375, -0.375]]], dtype=tf.float64)
        rhs = tf.constant([[[0.5], [0.25]]], dtype=tf.float64)
        result = session.run(matmul3_qq(lhs, rhs, nbit))
    assert result.item() == expected
