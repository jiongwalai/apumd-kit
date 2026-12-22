# SPDX-License-Identifier: LGPL-3.0-or-later
"""Values shared by the TensorFlow and PyTorch APUMD device packers."""

import numpy as np


def fparam_values(numb_fparam: int, net_size: int, weight: dict) -> list[np.float64]:
    """Return the two shared normalization words and all frame-weight rows.

    The v1 extension has room for one mean and one inverse standard
    deviation. Multiple parameters can share those values, but independent
    normalization cannot be represented without changing the device format.
    """
    nf = int(numb_fparam or 0)
    if nf == 0:
        return [np.float64(0.0), np.float64(0.0)]

    stats = []
    for key in ("fitting_attr.t_fparam_avg", "fitting_attr.t_fparam_istd"):
        values = np.asarray(weight[key], dtype=np.float64).reshape(-1)
        if values.size not in (1, nf) or not np.all(values == values[0]):
            raise ValueError(
                f"APUMD model.pb requires shared frame parameter statistics. "
                f"{key} must supply one common value for {nf} parameters."
            )
        stats.append(values[0])
    rows = np.asarray(weight["layer_0.fweight"], dtype=np.float64).reshape(-1)
    if rows.size != nf * net_size:
        raise ValueError(
            f"APUMD layer_0.fweight needs {nf * net_size} entries, got {rows.size}."
        )
    return [*stats, *rows]
