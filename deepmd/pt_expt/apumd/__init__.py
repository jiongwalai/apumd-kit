# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD training support for the PyTorch-Exportable (pt_expt) backend.

Mirrors the PT backend toolchain (``deepmd/pt/apumd``) for pt_expt: the same
``apumd`` config block, the same device-package export chain (mapt/wrap are
backend-agnostic npy pipelines imported from the PT package), and the same
quantized descriptor / tanh4 fitting math.  Only the model/trainer plumbing is
pt_expt-specific: models are built through the pt_expt registry (dpmodel
compute under torch) and training runs through the pt_expt Trainer.
"""
