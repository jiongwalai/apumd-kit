# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest

from deepmd.tf.apumd.utils.config import ApumdConfig
from deepmd.tf.apumd.utils.fio import FioDic, FioTxt


@pytest.mark.parametrize("suffix", [".json", ".npy", ".txt"])
def test_missing_file_defaults_are_fresh(tmp_path, suffix):
    reader = FioTxt() if suffix == ".txt" else FioDic()
    path = str(tmp_path / ("absent" + suffix))
    value = reader.load(path)
    assert not value
    assert reader.load(path) is not value
    assert reader.load(path, None) is None


@pytest.mark.parametrize(
    "version, m1, width, capacity, lanes",
    [
        ("1.1.1.0", 32, 128, 128, 32),
        ("1.1.2.0", 32, 128, 256, 64),
        ("1.1.3.0", 64, 256, 128, 64),
        ("1.1.4.0", 64, 256, 256, 128),
        ("1.1.5.0", 64, 128, 128, 64),
    ],
)
def test_hardware_dimensions(version, m1, width, capacity, lanes):
    config = ApumdConfig({})
    config.seed = [17, 29]
    cfg, model = config.set_jdata_by_version(version)
    assert model["model"]["descriptor"]["seed"] == 17
    assert model["model"]["fitting_net"]["seed"] == 29
    assert cfg["ctrl"]["MAX_NNEI"] == capacity
    assert cfg["ctrl"]["NSTDM"] == lanes
    assert cfg["ctrl"]["NSTDM_M1"] == m1
    assert cfg["fitn"]["neuron"] == [width] * 3
    assert model["apumd"]["net_size"] == width


def test_invalid_version_is_an_input_error():
    with pytest.raises(ValueError, match="Unsupported APUMD version"):
        ApumdConfig({}).set_jdata_by_version("1.1.0.0")
