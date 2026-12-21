# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from typing import (
    Any,
)

from deepmd.backend.backend import (
    Backend,
)

log = logging.getLogger(__name__)


def convert_backend(
    *,  # Enforce keyword-only arguments
    INPUT: str,
    OUTPUT: str,
    atomic_virial: bool = False,
    lower_kind: str = "preserve",
    **kwargs: Any,
) -> None:
    """Convert a model file from one backend to another.

    Parameters
    ----------
    INPUT : str
        The input model file.
    OUTPUT : str
        The output model file.
    atomic_virial : bool
        If True, export .pt2/.pte models with per-atom virial correction.
        This adds ~2.5x inference cost.  Default False.  Silently ignored
        (with a warning) for backends that don't support the flag.
    lower_kind : str
        What to do with the neighbor input kind (``lower_input_kind``)
        reported by the source.  ``"preserve"`` (default) forwards it to the
        target.  ``"auto"`` discards it and lets the target backend select
        its own lower; this is how a graph-lowered ``.pte``/``.pt2`` is
        turned into a ``.pth``.

    Notes
    -----
    Backend conversion preserves an explicit ``lower_input_kind`` reported by
    the source serializer. Sources without this metadata retain the target's
    automatic lower selection for backward compatibility. A target backend
    that cannot represent an explicit non-dense lower is rejected rather than
    silently changing the model function.  ``lower_kind="auto"`` lifts that
    rejection on request, with a warning: for a ``smooth_type_embedding``
    model the dense and the graph lower differ by up to ~1e-4.
    """
    if lower_kind not in ("preserve", "auto"):
        raise ValueError(f"Unsupported lower_kind {lower_kind!r}.")
    inp_backend: Backend = Backend.detect_backend_by_model(INPUT)()
    out_backend: Backend = Backend.detect_backend_by_model(OUTPUT)()
    inp_hook = inp_backend.serialize_hook
    out_hook = out_backend.deserialize_hook
    data = inp_hook(INPUT)
    import inspect

    sig = inspect.signature(out_hook)
    hook_kwargs: dict[str, Any] = {}
    lower_input_kind = data.get("lower_input_kind")
    if lower_kind == "auto":
        if lower_input_kind not in (None, "auto", "nlist"):
            log.warning(
                "Ignoring the source lower_input_kind %r: the output backend %s "
                "selects its own lower (lower_kind='auto'). For a "
                "smooth_type_embedding model the dense and the graph lower differ "
                "by up to ~1e-4; compare the two artifacts on representative "
                "frames.",
                lower_input_kind,
                out_backend.name,
            )
        # Schema-neutral formats serialize the dictionary without a lowering hook.
        data.pop("lower_input_kind", None)
        lower_input_kind = None
    if "lower_kind" in sig.parameters:
        hook_kwargs["lower_kind"] = (
            lower_input_kind if lower_input_kind is not None else "auto"
        )
    elif (
        lower_input_kind not in (None, "auto", "nlist")
        and not out_backend.preserves_lower_input_kind
    ):
        raise ValueError(
            f"Cannot preserve lower_input_kind {lower_input_kind!r} when "
            f"converting to output backend {out_backend.name!r}: its "
            "deserializer does not accept a lower_kind. Retrain or freeze the "
            "model with that backend instead of converting this artifact."
        )
    if "do_atomic_virial" in sig.parameters:
        hook_kwargs["do_atomic_virial"] = atomic_virial
    elif atomic_virial:
        log.warning(
            "--atomic-virial is only meaningful for pt_expt .pt2/.pte "
            "outputs; ignoring it for output backend %s",
            out_backend.name,
        )
    out_hook(OUTPUT, data, **hook_kwargs)
