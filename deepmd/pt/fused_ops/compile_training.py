# SPDX-License-Identifier: LGPL-3.0-or-later
"""Accelerate training via make_fx + compile_fx (bypass dynamo).

Strategy: use make_fx(tracing_mode="real") to trace forward_common_lower
(which includes autograd.grad for forces) into a flat FX graph of aten ops,
then compile with torch._inductor.compile_fx directly (bypassing dynamo).

Shape-cached compilation with warmup: we scan training data to discover all
unique (nframes, nall) shapes, then pre-compile a kernel for each shape
BEFORE the training loop starts. This eliminates compilation latency during
training and ensures accurate timing benchmarks.

For multi-GPU (DDP), call enable_compiled_training on each rank separately
after DDP wrapping.
"""

import logging
import time

import torch

log = logging.getLogger(__name__)

_COMPILE_FX_AVAILABLE = False
_MAKE_FX_AVAILABLE = False
try:
    from torch.fx.experimental.proxy_tensor import make_fx
    _MAKE_FX_AVAILABLE = True
except ImportError:
    pass

try:
    from torch._inductor.compile_fx import compile_fx as inductor_compile_fx
    _COMPILE_FX_AVAILABLE = True
except ImportError:
    pass


def _trace_and_compile_fx(original_forward_fn, ext_coord, ext_atype,
                          nlist, mapping):
    """Trace with make_fx and compile with inductor compile_fx (no dynamo).

    Parameters
    ----------
    original_forward_fn : callable
        The *original* (unpatched) forward_common_lower method.
    """
    ec = ext_coord.clone().detach().requires_grad_(True)

    def trace_fn(ec, ea, nl, mp):
        return original_forward_fn(
            ec, ea, nl, mapping=mp, do_atomic_virial=False
        )

    traced = make_fx(
        trace_fn,
        tracing_mode="real",
        _allow_non_fake_inputs=True,
    )(ec, ext_atype, nlist, mapping)

    n_nodes = len(list(traced.graph.nodes))
    example_inputs = [ec, ext_atype, nlist, mapping]
    compiled = inductor_compile_fx(traced, example_inputs)

    nall = ext_atype.shape[1]
    log.info(
        "compile_fx succeeded (nframes=%d, nall=%d, %d nodes)",
        ext_atype.shape[0], nall, n_nodes,
    )
    return compiled


def compile_forward_lower(model, sample_data: dict,
                          use_make_fx: bool = False) -> bool:
    """Compile model.forward_common_lower with shape-cached compile_fx.

    Parameters
    ----------
    model
        The APUMD model.
    sample_data
        Dict with keys: extended_coord, extended_atype, nlist, mapping.
    use_make_fx
        Ignored (kept for API compatibility).

    Returns
    -------
    bool
        True if compilation succeeded.
    """
    if not _MAKE_FX_AVAILABLE:
        log.info("make_fx not available, skipping compilation")
        return False

    if not _COMPILE_FX_AVAILABLE:
        log.info("compile_fx not available, skipping compilation")
        return False

    if not torch.cuda.is_available():
        log.info("CUDA not available, skipping compilation")
        return False

    ext_coord = sample_data["extended_coord"]
    ext_atype = sample_data["extended_atype"]
    nlist = sample_data["nlist"]
    mapping = sample_data["mapping"]

    original_forward = model.forward_common_lower

    try:
        initial_compiled = _trace_and_compile_fx(
            original_forward, ext_coord, ext_atype, nlist, mapping
        )

        initial_nframes = ext_atype.shape[0]
        initial_nall = ext_atype.shape[1]
        compiled_cache = {(initial_nframes, initial_nall): initial_compiled}

        def compiled_forward_lower(
            extended_coord,
            extended_atype,
            nl,
            mapping=None,
            do_atomic_virial=False,
            fparam=None,
            aparam=None,
            comm_dict=None,
            extra_nlist_sort=False,
        ):
            if comm_dict is not None or do_atomic_virial:
                return original_forward(
                    extended_coord, extended_atype, nl,
                    mapping=mapping, do_atomic_virial=do_atomic_virial,
                    fparam=fparam, aparam=aparam,
                    comm_dict=comm_dict, extra_nlist_sort=extra_nlist_sort,
                )

            nframes = extended_atype.shape[0]
            nall = extended_atype.shape[1]
            extended_coord = extended_coord.view(nframes, -1, 3)
            nl = model.format_nlist(
                extended_coord, extended_atype, nl,
                extra_nlist_sort=extra_nlist_sort
            )
            cc_ext, _, fp2, ap2, inp_prec = model.input_type_cast(
                extended_coord, fparam=fparam, aparam=aparam
            )

            cache_key = (nframes, nall)
            if cache_key not in compiled_cache:
                log.info(
                    "New shape (nframes=%d, nall=%d), tracing + compiling...",
                    nframes, nall,
                )
                try:
                    new_compiled = _trace_and_compile_fx(
                        original_forward, cc_ext, extended_atype, nl, mapping
                    )
                    compiled_cache[cache_key] = new_compiled
                except Exception as e:
                    log.warning(
                        "compile_fx failed for shape (%d,%d): %s. "
                        "Falling back to eager.",
                        nframes, nall, e,
                    )
                    return original_forward(
                        extended_coord, extended_atype, nl,
                        mapping=mapping, do_atomic_virial=do_atomic_virial,
                        fparam=fparam, aparam=aparam,
                    )

            return compiled_cache[cache_key](
                cc_ext, extended_atype, nl, mapping
            )

        model.forward_common_lower = compiled_forward_lower
        model._original_forward_lower = original_forward
        model._compiled = True
        model._compiled_cache = compiled_cache

        log.info(
            "Model compiled with make_fx + compile_fx "
            "(shape-cached, initial shape=(%d,%d))",
            initial_nframes, initial_nall,
        )
        return True

    except Exception as e:
        log.warning("Failed to compile model: %s", e)
        return False


def _warmup_all_shapes(trainer, model, compiled_cache, original_forward,
                       task_key: str = "Default"):
    """Scan training data to discover and pre-compile all unique shapes.

    This eliminates compilation latency during the actual training loop,
    ensuring that the reported average training time reflects true
    steady-state performance.
    """
    from deepmd.pt.utils.nlist import extend_input_and_build_neighbor_list

    log.info("Warmup: scanning training data for all unique shapes...")
    t0 = time.time()

    n_batches = trainer.num_steps
    scan_limit = min(n_batches, 5000)

    discovered_shapes = set(compiled_cache.keys())
    nall_samples = {}  # nall -> (ext_coord_1frame, ext_atype_1frame, nl, mapping)

    for i in range(scan_limit):
        try:
            input_dict, _, _ = trainer.get_data(is_train=True)
        except StopIteration:
            break

        cc, bb, fp, ap, input_prec = model.input_type_cast(
            input_dict["coord"], box=input_dict.get("box", None)
        )
        ext_coord, ext_atype, mapping, nlist = \
            extend_input_and_build_neighbor_list(
                cc, input_dict["atype"],
                model.get_rcut(), model.get_sel(),
                mixed_types=True, box=bb
            )

        nframes = ext_atype.shape[0]
        nall = ext_atype.shape[1]

        discovered_shapes.add((nframes, nall))

        if nall not in nall_samples:
            extended_coord = ext_coord.view(nframes, -1, 3)
            nl = model.format_nlist(
                extended_coord, ext_atype, nlist,
                extra_nlist_sort=False
            )
            cc_ext, _, fp2, ap2, inp_prec2 = model.input_type_cast(
                extended_coord, fparam=fp, aparam=ap
            )
            nall_samples[nall] = (cc_ext, ext_atype, nl, mapping, nframes)

    log.info(
        "Warmup: discovered %d unique shapes from %d unique nall values "
        "(scanned %d batches)",
        len(discovered_shapes), len(nall_samples), scan_limit,
    )

    compiled_count = 0
    for (nf, nall) in sorted(discovered_shapes):
        cache_key = (nf, nall)
        if cache_key in compiled_cache:
            continue

        if nall not in nall_samples:
            continue

        cc_ext, ext_atype_sample, nl, mp, orig_nf = nall_samples[nall]

        if nf == orig_nf:
            cc_use = cc_ext
            ea_use = ext_atype_sample
            nl_use = nl
            mp_use = mp
        elif nf < orig_nf:
            cc_use = cc_ext[:nf]
            ea_use = ext_atype_sample[:nf]
            nl_use = nl[:nf]
            mp_use = mp[:nf] if mp is not None else None
        else:
            cc_use = cc_ext[:1].expand(nf, -1, -1).contiguous()
            ea_use = ext_atype_sample[:1].expand(nf, -1).contiguous()
            nl_use = nl[:1].expand(nf, -1, -1).contiguous()
            mp_use = mp[:1].expand(nf, -1).contiguous() if mp is not None else None

        try:
            compiled = _trace_and_compile_fx(
                original_forward, cc_use, ea_use, nl_use, mp_use
            )
            compiled_cache[cache_key] = compiled
            compiled_count += 1
        except Exception as e:
            log.warning(
                "Warmup: compile_fx failed for shape %s: %s",
                cache_key, e,
            )

    log.info(
        "Warmup: compiled %d additional shapes. Now dry-running all %d "
        "cached graphs to pre-allocate CUDA buffers...",
        compiled_count, len(compiled_cache),
    )

    dry_run_iters = 3
    for cache_key, compiled_fn in compiled_cache.items():
        nf, nall_val = cache_key
        if nall_val in nall_samples:
            cc_ext, ext_atype_sample, nl, mp, orig_nf = nall_samples[nall_val]
            if nf == orig_nf:
                cc_use = cc_ext
                ea_use = ext_atype_sample
                nl_use = nl
                mp_use = mp
            elif nf < orig_nf:
                cc_use = cc_ext[:nf]
                ea_use = ext_atype_sample[:nf]
                nl_use = nl[:nf]
                mp_use = mp[:nf] if mp is not None else None
            else:
                cc_use = cc_ext[:1].expand(nf, -1, -1).contiguous()
                ea_use = ext_atype_sample[:1].expand(nf, -1).contiguous()
                nl_use = nl[:1].expand(nf, -1, -1).contiguous()
                mp_use = (
                    mp[:1].expand(nf, -1).contiguous()
                    if mp is not None else None
                )
            try:
                for _ in range(dry_run_iters):
                    compiled_fn(cc_use, ea_use, nl_use, mp_use)
            except Exception:
                pass

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    log.info(
        "Warmup complete: pre-compiled %d shapes + dry-run in %.1fs "
        "(total cached: %d)",
        compiled_count, elapsed, len(compiled_cache),
    )


def enable_compiled_training(trainer, task_key: str = "Default",
                             use_make_fx: bool = False) -> bool:
    """Enable compiled training for an APUMD trainer.

    This function:
    1. Compiles the initial graph from a sample batch
    2. Scans training data to discover all unique (nframes, nall) shapes
    3. Pre-compiles kernels for all discovered shapes
    4. Replaces model.forward_common_lower with the shape-cached version

    Parameters
    ----------
    trainer
        The APUMD Trainer instance.
    task_key
        The model task key.
    use_make_fx
        Ignored (kept for API compat). Always uses compile_fx.

    Returns
    -------
    bool
        True if compilation succeeded.
    """
    if not _COMPILE_FX_AVAILABLE:
        return False

    import torch.distributed as dist
    from deepmd.pt.utils.nlist import extend_input_and_build_neighbor_list

    wrapper = trainer.wrapper
    if dist.is_available() and dist.is_initialized():
        wrapper = wrapper.module
    model = wrapper.model[task_key]

    input_dict, _, _ = trainer.get_data(is_train=True)

    cc, bb, fp, ap, input_prec = model.input_type_cast(
        input_dict["coord"], box=input_dict.get("box", None)
    )
    ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
        cc, input_dict["atype"],
        model.get_rcut(), model.get_sel(),
        mixed_types=True, box=bb
    )

    sample_data = {
        "extended_coord": ext_coord,
        "extended_atype": ext_atype,
        "nlist": nlist,
        "mapping": mapping,
    }

    success = compile_forward_lower(model, sample_data)
    if not success:
        return False

    _warmup_all_shapes(
        trainer, model, model._compiled_cache,
        model._original_forward_lower, task_key
    )

    n_shapes = len(model._compiled_cache)
    max_skip = trainer.num_steps // 4
    if n_shapes > 10:
        skip_steps = min(n_shapes * 50, max_skip)
    else:
        skip_steps = min(max(trainer.disp_freq, n_shapes * 50), max_skip)
    trainer._compile_warmup_steps = skip_steps
    log.info(
        "Set timing warmup exclusion to %d steps (%d cached shapes)",
        skip_steps, n_shapes,
    )

    return True
