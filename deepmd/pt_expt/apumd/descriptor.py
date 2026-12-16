# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD descriptor hooks for pt_expt models.

Two gated injections, both no-ops unless an APUMD flow initialized the
module-level ``apumd_cfg`` (same fresh-process discipline as the PT backend):

- CNN mode: the smooth switch ``sw`` is replaced by the recovered-switch
  polynomial k(s) so training matches the TF APUMD CNN path and the FPGA
  hardware (see ``deepmd/pt/model/descriptor/se_atten.py``).
- QNN mode: the whole descriptor forward is replaced by the fixed-table
  quantized chain (raw ``(r^2, x, y, z)`` env-mat -> ``descrpt2r4`` ->
  ``filter_lower_R42GR`` -> ``filter_GR2D``), reusing the PT helper
  functions unchanged.
"""

from __future__ import annotations

import logging
from typing import (
    Any,
)

import torch

log = logging.getLogger(__name__)


def apumd_cnn_active() -> bool:
    """Whether the APUMD CNN switch replacement applies."""
    from deepmd.pt.apumd.utils.config import (
        apumd_cfg,
    )

    return bool(apumd_cfg.enable) and not bool(apumd_cfg.quantize_descriptor)


def apumd_quantize_active() -> bool:
    """Whether the APUMD QNN quantized descriptor forward applies."""
    from deepmd.pt.apumd.utils.config import (
        apumd_cfg,
    )

    return bool(apumd_cfg.enable) and bool(apumd_cfg.quantize_descriptor)


class _ApumdCNNEnvMatShim:
    """Replace ``sw`` with the APUMD recovered switch after ``env_mat.call``.

    ``EnvMat`` holds no parameters or buffers (it is a functional holder of
    ``rcut``/``rcut_smth``), so interposing this shim does not change the
    state-dict key layout of the descriptor.  All other attribute accesses
    delegate to the wrapped module.
    """

    def __init__(self, env_mat: Any, rcut_smth: float) -> None:
        self._env_mat = env_mat
        self._rcut_smth = float(rcut_smth)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env_mat, name)

    def call(self, coord_ext, atype_ext, nlist, mean, stddev):  # noqa: ANN001, ANN202
        dmatrix, diff, sw = self._env_mat.call(
            coord_ext, atype_ext, nlist, mean, stddev
        )
        # dmatrix: (nf, nloc, nnei, 4) normalized; atype: (nf, nloc)
        nf, nloc, nnei, _ = dmatrix.shape
        atype = atype_ext[:, :nloc]
        s_raw = dmatrix[..., 0]
        ntypes = mean.shape[0]
        t_avg = mean.reshape(ntypes, -1, 4)
        t_std = stddev.reshape(ntypes, -1, 4)
        avg_s = t_avg[:, 0, 0]
        std_s = t_std[:, 0, 0]
        avg_lookup = avg_s[atype.reshape(-1)].reshape(nf, nloc, 1)
        std_lookup = std_s[atype.reshape(-1)].reshape(nf, nloc, 1)
        recovered_r = s_raw * std_lookup + avg_lookup
        uu = 1.0 - self._rcut_smth * recovered_r
        k_switch = -uu * uu * uu + 1.0
        k_switch = torch.clamp(k_switch, 0.0, 1.0)
        nlist_mask = nlist != -1
        k_switch = k_switch * nlist_mask.to(k_switch.dtype)
        # keep the exact switch shape the un-shimmed env_mat produced
        # (nf x nloc x nnei x 1)
        sw = k_switch.reshape(dmatrix.shape[0], nloc, nnei, sw.shape[-1])
        return dmatrix, diff, sw

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)


def install_cnn_switch_shim(descriptor: Any) -> None:
    """Install the recovered-switch shim on a pt_expt DPA1 descriptor."""
    inner = getattr(descriptor, "se_atten", descriptor)
    if getattr(inner, "_apumd_cnn_shim", False):
        return
    inner.env_mat = _ApumdCNNEnvMatShim(inner.env_mat, inner.rcut_smth)
    inner._apumd_cnn_shim = True
    log.info("APUMD(pt_expt): recovered-switch env_mat shim installed")


def quantize_forward(
    descriptor: Any,
    nlist: torch.Tensor,
    coord_ext: torch.Tensor,
    atype_ext: torch.Tensor,
    type_embedding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, None, None, None, torch.Tensor]:
    """APUMD QNN quantized descriptor forward (dpmodel return convention).

    Returns the ``(grrg, rot_mat, g2, h2, sw)`` tuple dpmodel consumers expect;
    the ener fitting only consumes the descriptor itself, so the rotation
    slots are ``None`` (the standard dpmodel DPA1 path also returns ``None``
    for ``g2``/``h2``).
    """
    del type_embedding
    from deepmd.pt.apumd.descriptor.se_atten import (
        descrpt2r4_pt,
        filter_GR2D_pt,
        filter_lower_R42GR_pt,
    )
    from deepmd.pt.model.descriptor.env_mat import (
        prod_env_mat_apumd_quantize_pt,
    )

    inner = getattr(descriptor, "se_atten", descriptor)
    nframes, nloc, nnei = nlist.shape
    nb = nframes
    atype = atype_ext[:, :nloc]
    dmatrix, _diff, sw = prod_env_mat_apumd_quantize_pt(
        coord_ext,
        nlist,
        atype,
        inner.rcut,
        inner.rcut_smth,
        protection=inner.env_protection,
    )
    dmatrix_q, recovered_switch = descrpt2r4_pt(dmatrix, atype)
    dmatrix_q = dmatrix_q.view(-1, nnei, 4)
    nlist_safe = torch.where(nlist == -1, 0, nlist)
    nei_type = torch.gather(
        atype_ext,
        dim=1,
        index=nlist_safe.reshape(nb, nloc * nnei),
    ).reshape(nb, nloc, nnei)
    ntypes = inner.ntypes
    nei_type = torch.where(nlist == -1, ntypes, nei_type)
    gr = filter_lower_R42GR_pt(
        dmatrix_q.reshape(-1, nnei * 4),
        atype.reshape(-1),
        nei_type.reshape(-1, nnei),
        recovered_switch,
    )
    result, _qmat = filter_GR2D_pt(gr)
    return (
        result.view(nframes, nloc, -1),
        None,
        None,
        None,
        sw,
    )
