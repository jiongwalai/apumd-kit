# SPDX-License-Identifier: LGPL-3.0-or-later
"""Load the public APUMD API on demand to keep backend imports independent."""

from importlib import (
    import_module,
)

_EXPORTS = {
    "MapTable": "mapt",
    "Wrap": "wrap",
    "mapt": "mapt",
    "save_weight_pt": "freeze",
    "train_apumd": "train",
    "wrap": "wrap",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> object:
    """Expose the declared names without importing the whole training stack."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name = _EXPORTS[name]
    module = import_module(f".{module_name}", __name__)
    return module if name == module_name else getattr(module, name)
