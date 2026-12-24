# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise an opt-in Kokkos temperature and peak force guard on one GPU."""

import os
import re
import subprocess
from pathlib import (
    Path,
)

import pytest


@pytest.mark.parametrize(
    "case",
    ["pass", "temp", "force", "soft", "other_group", "removed", "replaced", "scalar"],
)
def test_apumd_guard(case: str, tmp_path: Path) -> None:
    """Two atoms in the group have force norm 7. A third has a larger force."""
    exe = os.getenv("DP_APUMD_LMP")
    if not exe:
        pytest.skip("set DP_APUMD_LMP to the Kokkos LAMMPS executable")
    limit_t = 1 if case == "temp" else 1500
    limit_f = 6.9 if case in ("force", "soft") else 7
    behavior = "soft" if case == "soft" else "hard"
    group = "all" if case == "other_group" else "fluid"
    run = "run 10"
    if case == "scalar":
        # Query at step zero and on steps outside the guard interval.
        # Change the force between runs at the same step to catch stale data.
        run = """thermo 2
thermo_style custom step f_check
run 4
unfix f
fix f fluid setforce 1 2 2
run 4"""
    if case in ("removed", "replaced"):
        run = 'run 10 pre no every 5 "uncompute measured"'
        if case == "replaced":
            run += ' "compute measured all temp/kk"'
    deck = f"""units metal
atom_style atomic
region box block 0 20 0 20 0 20
create_box 2 box
create_atoms 1 single 4 4 4
create_atoms 1 single 8 8 8
create_atoms 2 single 12 12 12
mass * 1
group fluid type 1
group solid type 2
velocity fluid set 3 0 0
pair_style zero 3
pair_coeff * *
fix f fluid setforce 2 3 6
fix s solid setforce 100 0 0
compute measured {group} temp/kk
fix check fluid apumd/guard/kk 5 measured {limit_t} {limit_f} error {behavior}
thermo 10
{run}
"""
    (tmp_path / "in.guard").write_text(deck)
    result = subprocess.run(
        [
            str(Path(exe).resolve()),
            "-k",
            "on",
            "g",
            "1",
            "-sf",
            "kk",
            "-in",
            "in.guard",
        ],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=60,
        text=True,
        check=False,
    )
    log = result.stdout
    assert (result.returncode == 0) == (case in ("pass", "soft", "scalar")), log
    if case in ("removed", "replaced", "other_group"):
        assert "same group" in log, log
    elif case == "scalar":
        rows = re.findall(r"(?m)^[ \t]*(\d+)[ \t]+([\d.eE+-]+)[ \t]*$", log)
        assert [(int(i), float(f)) for i, f in rows] == [
            (0, 7),
            (2, 7),
            (4, 7),
            (4, 3),
            (6, 3),
            (8, 3),
        ], log
    elif case == "pass":
        assert "for 10 steps" in log and "guard triggered" not in log, log
    else:
        assert "APUMD guard triggered at step 5" in log, log
        assert "peak force 7)" in log, log
        if case == "soft":
            assert "for 5 steps" in log, log
