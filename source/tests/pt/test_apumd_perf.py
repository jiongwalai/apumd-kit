# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare APUMD mapping time in separate PyTorch and TensorFlow environments."""

import json
import shutil
import subprocess
from pathlib import (
    Path,
)

import pytest

ROOT = Path(__file__).resolve().parents[3]
REF_DIR = ROOT / "source" / "tests" / "tf"
CONFIG = REF_DIR / "apumd" / "ref" / "config_v1_cnn.npy"
WEIGHT = REF_DIR / "nvnmd" / "ref" / "weight_v1_cnn.npy"


def _build_time(conda: str, backend: str, output: Path) -> float:
    # Pass paths as arguments so spaces and quoting work across platforms.
    script = (
        "import sys, time; "
        f"from deepmd.{backend}.apumd.entrypoints.mapt import MapTable; "
        "start = time.perf_counter(); "
        "MapTable(*sys.argv[1:]).build_map(); "
        "print('map_seconds=', time.perf_counter() - start)"
    )
    result = subprocess.run(
        [
            conda,
            "run",
            "-n",
            f"deepmd-{backend}",
            "python",
            "-c",
            script,
            str(CONFIG),
            str(WEIGHT),
            str(output),
        ],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    for line in result.stdout.splitlines():
        if line.startswith("map_seconds="):
            return float(line.split("=", 1)[1])
    raise AssertionError(f"Missing {backend} mapping time in output: {result.stdout}")


def test_mapt_build_perf_ratio_pt_vs_tf(tmp_path: Path):
    conda = shutil.which("conda")
    if conda is None:
        pytest.skip("conda is required to compare PT and TF mapping times")
    result = subprocess.run(
        [conda, "env", "list", "--json"],
        check=True,
        text=True,
        capture_output=True,
    )
    available = {Path(p).name for p in json.loads(result.stdout)["envs"]}
    missing = {"deepmd-pt", "deepmd-tf"} - available
    if missing:
        pytest.skip(f"Missing conda environments: {', '.join(sorted(missing))}")

    t_pt = _build_time(conda, "pt", tmp_path / "pt.npy")
    t_tf = _build_time(conda, "tf", tmp_path / "tf.npy")
    assert t_pt > 0.0 and t_tf > 0.0
    assert t_pt <= 2.0 * t_tf
