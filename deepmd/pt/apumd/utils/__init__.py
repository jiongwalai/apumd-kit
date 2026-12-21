# SPDX-License-Identifier: LGPL-3.0-or-later
"""Load the public APUMD API on demand to keep backend imports independent."""

from importlib import (
    import_module,
)

_EXPORTS = {
    "Encode": "encode",
    "FioBin": "fio",
    "FioDic": "fio",
    "FioTxt": "fio",
    "add_flt_apumd": "network",
    "apumd_args": "argcheck",
    "apumd_cfg": "config",
    "copy_flt_apumd": "network",
    "dotmul_flt_apumd": "network",
    "flt_apumd": "network",
    "get_filter_weight": "weight",
    "get_fitnet_weight": "weight",
    "map_apumd": "op",
    "map_flt_apumd": "network",
    "matmul_fitnet_apumd": "network",
    "matmul_flt2fix_apumd": "network",
    "matmul_flt_apumd": "network",
    "mul_flt_apumd": "network",
    "qf": "network",
    "qr": "network",
    "quantize_apumd": "network",
    "tanh4": "network",
    "tanh4_flt_apumd": "network",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> object:
    """Expose the declared names without importing the whole training stack."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name = _EXPORTS[name]
    module = import_module(f".{module_name}", __name__)
    return module if name == module_name else getattr(module, name)
