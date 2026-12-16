# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import annotations

import re
import shutil
import subprocess


def _run_and_get_last_float(cmd: str) -> float:
    proc = subprocess.run(cmd, shell=True, check=True, text=True, capture_output=True)
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    vals = re.findall(r"([0-9]+(?:\.[0-9]+)?)", text)
    assert vals, f"no numeric runtime found in output:\n{text}"
    return float(vals[-1])


def test_mapt_build_perf_ratio_pt_vs_tf():
    # Phase-6 lightweight performance gate:
    # compare the same mapt build workload between PT and TF in dedicated conda envs.
    if shutil.which("conda") is None:
        return

    cmd_pt = (
        'conda run -n deepmd-pt python -c "'
        "import time;"
        "from deepmd.pt.apumd.entrypoints.mapt import MapTable;"
        "t=time.perf_counter();"
        "MapTable('source/tests/tf/apumd/ref/config_v0_cnn.npy',"
        "'source/tests/tf/apumd/ref/weight_v0_cnn.npy','/tmp/map_pt_perf.npy').build_map();"
        "print(time.perf_counter()-t)"
        '"'
    )
    cmd_tf = (
        'conda run -n deepmd-tf python -c "'
        "import time;"
        "from deepmd.tf.apumd.entrypoints.mapt import MapTable;"
        "t=time.perf_counter();"
        "MapTable('source/tests/tf/apumd/ref/config_v0_cnn.npy',"
        "'source/tests/tf/apumd/ref/weight_v0_cnn.npy','/tmp/map_tf_perf.npy').build_map();"
        "print(time.perf_counter()-t)"
        '"'
    )

    t_pt = _run_and_get_last_float(cmd_pt)
    t_tf = _run_and_get_last_float(cmd_tf)
    assert t_pt > 0.0 and t_tf > 0.0
    # Plan target: PT should not be significantly worse; keep <=2x as hard ceiling.
    assert t_pt <= 2.0 * t_tf
