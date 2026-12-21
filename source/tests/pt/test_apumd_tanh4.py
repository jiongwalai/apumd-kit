# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the smooth tanh4 activation used before device quantization."""

import pytest
import torch

from deepmd.dpmodel.utils.network import (
    get_activation_fn,
)
from deepmd.pt.apumd.utils.network import (
    tanh4,
)
from deepmd.pt.utils.utils import (
    ActivationFn,
)
from deepmd.pt_expt.utils.network import (
    _torch_activation,
)


@pytest.mark.parametrize("backend", ["pt", "pt_expt", "dpmodel", "apumd"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tanh4_derivatives(backend: str, dtype: torch.dtype) -> None:
    """Zero inputs must propagate gradients through the linear term."""
    x = torch.tensor(
        [-3, -2, -1.5, -0.125, 0, 0.125, 1.5, 2, 3],
        dtype=dtype,
        device="cpu",
        requires_grad=True,
    )
    if backend == "pt":
        y = ActivationFn("tanh4")(x)
    elif backend == "pt_expt":
        y = _torch_activation(x, "tanh4")
    elif backend == "dpmodel":
        y = get_activation_fn("tanh4")(x)
    else:
        y = tanh4(x)

    (first,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), x)
    a = x.detach().abs().clamp(max=2)
    sign = x.detach().sign()
    torch.testing.assert_close(y, sign * (a + a**4 / 16 - a**3 / 4))
    torch.testing.assert_close(first, 1 + a**3 / 4 - 3 * a**2 / 4)
    torch.testing.assert_close(second, sign * (3 * a**2 / 4 - 3 * a / 2))
