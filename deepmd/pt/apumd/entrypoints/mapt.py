# SPDX-License-Identifier: LGPL-3.0-or-later
"""PT APUMD map table entrypoint.

Implements MapTable for building APUMD mapping tables using PyTorch.
map_flt usage:
- Forward validation mode: table holds value coefs, table_grad=0 (or zeros)
- Backward mode: table_grad holds gradient coefs, used in autograd backward
"""

import logging
import os
from typing import (
    Optional,
    Union,
)

import numpy as np
import torch

from deepmd.pt.apumd.data.data import (
    jdata_deepmd_input,
    jdata_sys,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.fio import (
    FioDic,
)
from deepmd.pt.apumd.utils.network import (
    map_flt_apumd,
)
from deepmd.pt.apumd.utils.weight import (
    get_filter_type_weight,
    get_filter_weight,
    get_normalize,
    get_type_embedding_weight,
)

log = logging.getLogger(__name__)


class MapTable:
    r"""Generate the mapping table describing the relationship of
    atomic distance, cutoff function, and embedding matrix.

    Three mapping tables will be built:

    | :math:`r^2_{ji} \rightarrow s_{ji}`
    | :math:`r^2_{ji} \rightarrow h_{ji}`
    | :math:`r^2_{ji} \rightarrow \mathcal{G}_{ji}`

    where :math:`s_{ji}` is cut-off function,
    :math:`h_{ji} = \frac{s(r_{ji})}{r_{ji}}`, and
    :math:`\mathcal{G}_{ji}` is embedding matrix.

    map_flt usage:
    - Forward: table = value coefs, table_grad = zeros (or unused)
    - Backward: table_grad = gradient coefs, used for dydx in autograd
    """

    def __init__(self, config_file: str, weight_file: str, map_file: str) -> None:
        self.config_file = config_file
        self.weight_file = weight_file
        self.map_file = map_file

        jdata = jdata_deepmd_input["apumd"].copy()
        jdata["config_file"] = config_file
        jdata["weight_file"] = weight_file
        jdata["map_file"] = map_file
        jdata["enable"] = True

        # Read version from config_file so it takes priority over default version=0
        if config_file and os.path.isfile(config_file):
            try:
                _cfg = np.load(config_file, allow_pickle=True)[0]
                _ctrl = _cfg.get("ctrl", {})
                _version = int(_ctrl.get("VERSION", jdata.get("version", 0)))
                jdata["version"] = _version
            except Exception:
                pass

        self.Gs_Gt_mode = 2
        apumd_cfg.init_from_jdata(jdata)

    def build_map(self) -> dict:
        """Build mapping table and save to map_file."""
        if self.Gs_Gt_mode == 0:
            self.shift_Gs = 1
            self.shift_Gt = 0
        if self.Gs_Gt_mode == 1:
            self.shift_Gs = 0
            self.shift_Gt = 1
        if self.Gs_Gt_mode == 2:
            self.shift_Gs = 0
            self.shift_Gt = 0

        M = apumd_cfg.dscp["M1"]
        if apumd_cfg.version == 1:
            ndim = 1

        dic_u2s, dic_u2s_ref = self.run_u2s()
        dic_s2g, dic_s2g_ref = self.run_s2g(
            with_reference=jdata_sys.get("debug", False)
        )
        if apumd_cfg.version == 1:
            dic_t2g = self.run_t2g()
            dic_std = self.build_davg_dstd()

        dic_map1 = {}
        u = np.reshape(dic_u2s["u"], [-1])
        cfg_u2s = [[u[0], u[512], u[1] - u[0], 0, 512]]
        dic_map1["s"], dic_map1["s_grad"] = self.build_map_coef(
            cfg_u2s,
            u,
            dic_u2s["s"],
            dic_u2s["s_grad"],
            dic_u2s["s_grad_grad"],
            ndim,
            1,
        )
        dic_map1["h"], dic_map1["h_grad"] = self.build_map_coef(
            cfg_u2s,
            u,
            dic_u2s["h"],
            dic_u2s["h_grad"],
            dic_u2s["h_grad_grad"],
            ndim,
            1,
        )
        dic_map1["k"], dic_map1["k_grad"] = self.build_map_coef(
            cfg_u2s,
            u,
            dic_u2s["k"],
            dic_u2s["k_grad"],
            dic_u2s["k_grad_grad"],
            ndim,
            1,
        )

        dic_map2 = {}
        s = np.reshape(dic_s2g["s"], [-1])
        cfg_s2g = [
            [s[0], s[256], s[1] - s[0], 0, 256],
            [s[0], s[8192], s[32] - s[0], 256, 512],
        ]
        dic_map2["g"], dic_map2["g_grad"] = self.build_map_coef(
            cfg_s2g,
            s,
            dic_s2g["g"],
            dic_s2g["g_grad"],
            dic_s2g["g_grad_grad"],
            ndim,
            M,
        )

        if apumd_cfg.version == 1:
            dic_map3 = {}
            dic_map3["t_ebd"] = dic_t2g["t_ebd"]
            dic_map3["gt"] = dic_t2g["gt"]
            dic_map4 = {}
            dic_map4["davg_opp"] = dic_std["davg_opp"]
            dic_map4["dstd_inv"] = dic_std["dstd_inv"]

        if jdata_sys.get("debug", False):
            dic_u2s_prd = self.mapping(dic_u2s_ref["u"], dic_map1, cfg_u2s)
            dic_s2g_prd = self.mapping(dic_s2g_ref["s"], dic_map2, cfg_s2g)
            self.plot_lines(dic_u2s_ref["u"], dic_u2s_prd, dic_u2s_ref)
            self.plot_lines(dic_s2g_ref["s"], dic_s2g_prd, dic_s2g_ref)

        self.map = {}
        self.map["cfg_u2s"] = cfg_u2s
        self.map["cfg_s2g"] = cfg_s2g
        self.map.update(dic_map1)
        self.map.update(dic_map2)
        if apumd_cfg.version == 1:
            self.map.update(dic_map3)
            self.map.update(dic_map4)

        FioDic().save(self.map_file, self.map)
        log.info("APUMD: finish building mapping table")
        return self.map

    def mapping(
        self,
        x: np.ndarray,
        dic_map: dict,
        cfgs: list[list],
    ) -> dict:
        r"""Evaluate value by mapping table (pure numpy)."""
        n = len(x)
        dic_val = {}
        for key in dic_map.keys():
            val = dic_map[key]
            is_list = isinstance(val, list)
            if not is_list:
                val = [val]
            dats = []
            for ii in range(len(val)):
                val_i = val[ii]
                nr = np.shape(val_i)[0]
                nc = np.shape(val_i)[1] // 4
                dat_i = np.zeros([n, nc])
                for kk in range(n):
                    xk = x[kk]
                    for cfg in cfgs:
                        x0, x1, dx, N0, N1 = cfg
                        if (xk >= x0) and (xk <= x1):
                            break
                    idx = np.int32(np.floor((xk - x0) / dx))
                    dxx = xk - idx * dx - x0
                    idx_k = idx + N0
                    dxx_k = dxx
                    if idx_k >= N1:
                        idx_k = N1 - 1
                        dxx_k = dx
                    coef = val_i[idx_k]
                    coef = np.reshape(coef, [nc, 4])
                    a, b, c, d = coef[:, 0], coef[:, 1], coef[:, 2], coef[:, 3]
                    dat_i[kk, :] = d + (c + (b + a * dxx_k) * dxx_k) * dxx_k
                dats.append(dat_i)
            if not is_list:
                dats = dats[0]
            dic_val[key] = dats
        return dic_val

    def mapping2(
        self,
        x: np.ndarray,
        dic_map: dict,
        cfgs: list[list],
    ) -> dict:
        r"""Evaluate value by map_flt_apumd (forward mode: table=value, table_grad=0)."""
        n = len(x)
        dic_val = {}
        for key in dic_map.keys():
            val = dic_map[key]
            is_list = isinstance(val, list)
            if not is_list:
                val = [val]
            dats = []
            for ii in range(len(val)):
                val_i = val[ii]
                table = torch.tensor(val_i, dtype=torch.float64)
                table_grad = torch.zeros_like(table)
                table_info = torch.tensor(
                    np.reshape(np.array(cfgs), [-1]), dtype=torch.float64
                )
                x_t = torch.tensor(x, dtype=torch.float64)
                dat_i = map_flt_apumd(x_t, table, table_grad, table_info)
                dat_i = dat_i.detach().numpy().reshape(n, -1)
                dats.append(dat_i)
            if not is_list:
                dats = dats[0]
            dic_val[key] = dats
        return dic_val

    def plot_lines(self, x, dic1, dic2=None) -> None:
        r"""Plot lines to see accuracy."""
        pass

    def build_map_coef(
        self,
        cfgs: list[list],
        x: np.ndarray,
        ys: Union[np.ndarray, list],
        grads: Union[np.ndarray, list],
        grad_grads: Union[np.ndarray, list],
        Nr: int,
        Nc: int,
    ) -> tuple:
        r"""Build mapping table coefficient (cubic Hermite)."""
        coefs = []
        coef_grads = []
        is_list = isinstance(ys, list)
        for ii in range(Nr):
            if is_list:
                y_i = ys[ii]
                grad_i = grads[ii]
                grad_grad_i = grad_grads[ii]
            else:
                y_i = ys
                grad_i = grads
                grad_grad_i = grad_grads

            coef_i = []
            coef_grad_i = []
            for jj in range(Nc):
                y_ij = y_i[:, jj]
                grad_ij = grad_i[:, jj]
                grad_grad_ij = grad_grad_i[:, jj]
                coef_ij = self.cal_coef4(cfgs, x, y_ij, grad_ij)
                coef_grad_ij = self.cal_coef4(cfgs, x, grad_ij, grad_grad_ij)
                coef_i.append(coef_ij)
                coef_grad_i.append(coef_grad_ij)
            coef_i = np.concatenate(coef_i, axis=1)
            coef_grad_i = np.concatenate(coef_grad_i, axis=1)
            coefs.append(coef_i)
            coef_grads.append(coef_grad_i)
        if not is_list:
            coefs = coefs[0]
            coef_grads = coef_grads[0]
        return coefs, coef_grads

    def cal_coef4(
        self,
        cfgs: list[list],
        x: np.ndarray,
        y: np.ndarray,
        dy: np.ndarray,
    ) -> np.ndarray:
        r"""Build cubic Hermite coef for one line: a x^3 + b x^2 + c x + d = y."""
        x = np.reshape(x, [-1])
        coefs = []
        for cfg in cfgs:
            x0, x1, dx, N0, N1 = cfg
            Nd = N1 - N0
            diff_x = np.abs((x - x0) - np.round((x - x0) / dx) * dx)
            idx = np.logical_and(np.logical_and(x >= x0, x <= x1), diff_x < 1.0e-6)
            y0 = y[idx][:-1]
            y1 = y[idx][1:]
            dy0 = dy[idx][:-1]
            dy1 = dy[idx][1:]
            y0 = y0[:Nd]
            y1 = y1[:Nd]
            dy0 = dy0[:Nd]
            dy1 = dy1[:Nd]

            a = (dx * dy1 - 2 * y1 + dx * dy0 + 2 * y0) / dx**3
            b = (3 * y1 - dx * dy1 - 2 * dx * dy0 - 3 * y0) / dx**2
            c = dy0
            d = y0
            coef = np.concatenate([a, b, c, d])
            coef = np.transpose(np.reshape(coef, [4, -1]))
            coefs.append(coef)
        coefs = np.concatenate(coefs)
        return coefs

    def build_grad_pt(
        self,
        x: torch.Tensor,
        y: Union[torch.Tensor, list[torch.Tensor]],
        Nr: int,
        Nc: int,
        *,
        detach: bool = False,
    ) -> tuple:
        r"""Build gradient of y w.r.t. x using torch.autograd.grad."""
        is_list = isinstance(y, list)
        grads = []
        grad_grads = []
        for ii in range(Nr):
            y_i = y[ii] if is_list else y
            grad_i = []
            grad_grad_i = []
            for jj in range(Nc):
                y_ij = y_i[:, jj]
                grad_ij = torch.autograd.grad(
                    y_ij.sum(), x, create_graph=True, retain_graph=True
                )[0]
                grad_grad_ij = torch.autograd.grad(grad_ij.sum(), x, retain_graph=True)[
                    0
                ]
                # Once the second derivative is available, table export needs
                # only the values. Keeping all M1 first-order graphs alive
                # retains the intermediate activations of every channel.
                grad_i.append(grad_ij.detach() if detach else grad_ij)
                grad_grad_i.append(grad_grad_ij)
            grad_i = torch.cat(grad_i, dim=1)
            grad_grad_i = torch.cat(grad_grad_i, dim=1)
            grads.append(grad_i)
            grad_grads.append(grad_grad_i)
        if not is_list:
            grads = grads[0]
            grad_grads = grad_grads[0]
        return grads, grad_grads

    def build_u2s(
        self, r2: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        r"""Build s, h from r2 (u = r^2). s=s(r2), h=s/r."""
        rmin = apumd_cfg.dscp["rcut_smth"]
        rmax = apumd_cfg.dscp["rcut"]
        dmin = apumd_cfg.dscp["dmin"]

        min_dist = rmin
        if "train_attr.min_nbor_dist" in apumd_cfg.weight.keys():
            min_dist = apumd_cfg.weight["train_attr.min_nbor_dist"]
        if dmin > 1e-6:
            min_dist = dmin
        min_dist = 0.5 if (min_dist > 0.5) else (min_dist - 0.1)

        r = torch.sqrt(r2)
        r_ = torch.clamp(r, rmin, rmax)
        r__ = torch.clamp(r, min_dist, rmax)
        uu = (r_ - rmin) / (rmax - rmin)
        vv = uu * uu * uu * (-6 * uu * uu + 15 * uu - 10) + 1

        if apumd_cfg.version == 1:
            s = vv / r__
            h = s / r__
            kk = 1 - rmin * s
            k = -kk * kk * kk + 1
            k = torch.clamp(k, 0.0, 1.0)
            s = torch.reshape(s, [-1, 1])
            h = torch.reshape(h, [-1, 1])
            k = torch.reshape(k, [-1, 1])
            return [s], [h], [k]

        return [], [], []

    def build_u2s_grad(self) -> dict:
        r"""Build u2s graph with gradients."""
        if apumd_cfg.version == 1:
            ndim = 1

        dic_ph = {}
        dic_ph["u"] = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True)
        dic_ph["s"], dic_ph["h"], dic_ph["k"] = self.build_u2s(dic_ph["u"])
        dic_ph["s_grad"], dic_ph["s_grad_grad"] = self.build_grad_pt(
            dic_ph["u"], dic_ph["s"], ndim, 1
        )
        dic_ph["h_grad"], dic_ph["h_grad_grad"] = self.build_grad_pt(
            dic_ph["u"], dic_ph["h"], ndim, 1
        )
        dic_ph["k_grad"], dic_ph["k_grad_grad"] = self.build_grad_pt(
            dic_ph["u"], dic_ph["k"], ndim, 1
        )
        return dic_ph

    def run_u2s(self) -> tuple[dict, dict]:
        r"""Run u2s graph to get mapping table values."""
        if apumd_cfg.version == 1:
            ndim = 1
        avg, std = get_normalize(apumd_cfg.weight)
        avg = np.float64(avg)
        std = np.float64(std)
        rc_max = apumd_cfg.dscp["rc_max"]

        N = 512
        N2 = int(rc_max**2)
        u_np = N2 * np.reshape(np.arange(0, N + 1) / N, [-1, 1]).astype(np.float64)
        u2_np = N2 * np.reshape(np.arange(0, N * 16 + 1) / (N * 16), [-1, 1]).astype(
            np.float64
        )

        res_dic = self._run_u2s_batch(u_np, ndim, avg, std)
        res_dic2 = self._run_u2s_batch(u2_np, ndim, avg, std)

        res_dic["u"] = u_np
        res_dic2["u"] = u2_np

        for tt in range(ndim):
            res_dic["s"][tt][0] = -avg[tt, 0] / std[tt, 0]
            res_dic["s_grad"][tt][0] = 0
            res_dic["s_grad_grad"][tt][0] = 0
            res_dic["h"][tt][0] = 0
            res_dic["h_grad"][tt][0] = 0
            res_dic["h_grad_grad"][tt][0] = 0
            res_dic["k"][tt][0] = 0
            res_dic["k_grad"][tt][0] = 0
            res_dic["k_grad_grad"][tt][0] = 0
            res_dic2["s"][tt][0] = -avg[tt, 0] / std[tt, 0]
            res_dic2["s_grad"][tt][0] = 0
            res_dic2["s_grad_grad"][tt][0] = 0
            res_dic2["h"][tt][0] = 0
            res_dic2["h_grad"][tt][0] = 0
            res_dic2["h_grad_grad"][tt][0] = 0
            res_dic2["k"][tt][0] = 0
            res_dic2["k_grad"][tt][0] = 0
            res_dic2["k_grad_grad"][tt][0] = 0
            if apumd_cfg.version == 1:
                res_dic["s"][tt][0] = 0
                res_dic2["s"][tt][0] = 0

        return res_dic, res_dic2

    def _run_u2s_batch(
        self,
        u_np: np.ndarray,
        ndim: int,
        avg: np.ndarray,
        std: np.ndarray,
    ) -> dict:
        u = torch.tensor(u_np, dtype=torch.float64, requires_grad=True)
        s_list, h_list, k_list = self.build_u2s(u)
        s_grad, s_grad_grad = self.build_grad_pt(u, s_list, ndim, 1)
        h_grad, h_grad_grad = self.build_grad_pt(u, h_list, ndim, 1)
        k_grad, k_grad_grad = self.build_grad_pt(u, k_list, ndim, 1)

        s_np = [s.detach().numpy() for s in s_list]
        h_np = [h.detach().numpy() for h in h_list]
        k_np = [k.detach().numpy() for k in k_list]
        s_grad_np = (
            [g.detach().numpy() for g in s_grad]
            if isinstance(s_grad, list)
            else [s_grad.detach().numpy()]
        )
        s_gg_np = (
            [g.detach().numpy() for g in s_grad_grad]
            if isinstance(s_grad_grad, list)
            else [s_grad_grad.detach().numpy()]
        )
        h_grad_np = (
            [g.detach().numpy() for g in h_grad]
            if isinstance(h_grad, list)
            else [h_grad.detach().numpy()]
        )
        h_gg_np = (
            [g.detach().numpy() for g in h_grad_grad]
            if isinstance(h_grad_grad, list)
            else [h_grad_grad.detach().numpy()]
        )
        k_grad_np = (
            [g.detach().numpy() for g in k_grad]
            if isinstance(k_grad, list)
            else [k_grad.detach().numpy()]
        )
        k_gg_np = (
            [g.detach().numpy() for g in k_grad_grad]
            if isinstance(k_grad_grad, list)
            else [k_grad_grad.detach().numpy()]
        )

        return {
            "s": s_np,
            "h": h_np,
            "k": k_np,
            "s_grad": s_grad_np,
            "s_grad_grad": s_gg_np,
            "h_grad": h_grad_np,
            "h_grad_grad": h_gg_np,
            "k_grad": k_grad_np,
            "k_grad_grad": k_gg_np,
        }

    def build_s2g(self, s: torch.Tensor) -> list[torch.Tensor]:
        r"""Build s->G embedding from switch function s."""
        if apumd_cfg.version == 1:
            ntype = 1

        xyz_scatters = []
        for tt2 in range(ntype):
            wbs = [get_filter_weight(apumd_cfg.weight, tt2, ll) for ll in range(1, 5)]
            xyz_scatter = self.build_embedding_net(s, wbs)
            xyz_scatters.append(xyz_scatter)
        return xyz_scatters

    def build_s2g_grad(self) -> dict:
        r"""Build s2g graph with gradients."""
        M1 = apumd_cfg.dscp["M1"]
        if apumd_cfg.version == 1:
            ndim = 1
            shift = self.shift_Gs

        dic_ph = {}
        dic_ph["s"] = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True)
        g_list = self.build_s2g(dic_ph["s"])
        dic_ph["g"] = [g + shift for g in g_list]
        dic_ph["g_grad"], dic_ph["g_grad_grad"] = self.build_grad_pt(
            dic_ph["s"], dic_ph["g"], ndim, M1
        )
        return dic_ph

    def run_s2g(self, *, with_reference: bool = True) -> tuple[dict, dict]:
        r"""Evaluate the coefficient grid and optionally the dense debug grid."""
        smin = apumd_cfg.dscp["smin"]
        smax = apumd_cfg.dscp["smax"]
        if smin == -2:
            davg, dstd = get_normalize(apumd_cfg.weight)
            apumd_cfg.get_s_range(davg, dstd)
            smin = apumd_cfg.dscp["smin"]
            smax = apumd_cfg.dscp["smax"]

        N = 8192
        N2 = 32
        log.info("the range of s is [%s, %s]", smin, smax)
        if (smax - smin) > 32.0:
            log.warning("the range of s is over the limit (smax - smin) > 32.0")
        prec = N / N2
        smin_ = np.floor(smin * prec - 1) / prec

        s_np = (
            N2 * np.reshape(np.arange(0, N + 1) / N, [-1, 1]).astype(np.float64) + smin_
        )
        res_dic = self._run_s2g_batch(s_np)
        res_dic["s"] = s_np
        # The device coefficients use only the original 8,193 grid points.
        # Retain the dense reference for debug plots and direct API callers.
        if not with_reference:
            return res_dic, {}

        s2_np = (
            N2
            * np.reshape(np.arange(0, N * 16 + 1) / (N * 16), [-1, 1]).astype(
                np.float64
            )
            + smin_
        )

        return res_dic, self._run_s2g_reference(s2_np)

    def _run_s2g_reference(self, samples: np.ndarray) -> dict:
        """Evaluate every dense sample in order with bounded autograd storage."""
        batch_size = int(os.environ.get("APUMD_MAP_S2G_BATCH", "4096"))
        if batch_size <= 0:
            raise ValueError("APUMD_MAP_S2G_BATCH must be positive")
        result = {"s": samples}
        for start in range(0, len(samples), batch_size):
            rows = slice(start, start + batch_size)
            batch = self._run_s2g_batch(samples[rows])
            for key, arrays in batch.items():
                if start == 0:
                    result[key] = [
                        np.empty((len(samples), *a.shape[1:]), dtype=a.dtype)
                        for a in arrays
                    ]
                if len(result[key]) != len(arrays):
                    raise ValueError("Inconsistent s2g batch width")
                for column, src in enumerate(arrays):
                    result[key][column][rows] = src
        return result

    def _run_s2g_batch(self, s_np: np.ndarray) -> dict:
        s = torch.tensor(s_np, dtype=torch.float64, requires_grad=True)
        g_list = self.build_s2g(s)
        ndim = len(g_list)
        M1 = apumd_cfg.dscp["M1"]
        shift = self.shift_Gs
        g_list_shifted = [g + shift for g in g_list]
        g_grad, g_grad_grad = self.build_grad_pt(
            s, g_list_shifted, ndim, M1, detach=True
        )

        g_np = [g.detach().numpy() for g in g_list_shifted]
        g_grad_np = (
            [g.detach().numpy() for g in g_grad]
            if isinstance(g_grad, list)
            else [g_grad.detach().numpy()]
        )
        g_gg_np = (
            [g.detach().numpy() for g in g_grad_grad]
            if isinstance(g_grad_grad, list)
            else [g_grad_grad.detach().numpy()]
        )

        return {
            "g": g_np,
            "g_grad": g_grad_np,
            "g_grad_grad": g_gg_np,
        }

    def build_t2g(self) -> dict:
        r"""Build t->G type embedding."""
        ntype = apumd_cfg.dscp["ntype"]
        types = torch.arange(ntype, dtype=torch.int64)
        ebd_type = torch.nn.functional.one_hot(types, ntype).to(torch.float64)
        ebd_type = torch.reshape(ebd_type, [-1, ntype])

        wbs = [get_type_embedding_weight(apumd_cfg.weight, ll) for ll in range(1, 5)]
        ebd_type = self.build_embedding_net(ebd_type, wbs, None)
        last_type = torch.zeros(1, ebd_type.shape[1], dtype=torch.float64)
        ebd_type = torch.cat([ebd_type, last_type], 0)

        dic_ph = {}
        dic_ph["t_ebd"] = ebd_type
        type_embedding = dic_ph["t_ebd"]
        padding_ntypes = type_embedding.shape[0]

        # TF mapt.build_t2g ALWAYS uses two-side embedding (concat nei+center)
        # regardless of type_one_side.  The strip embedding weights
        # (filter_type_all.matrix_*_two_side_ebd) are trained with shape
        # (2*tebd_dim, neuron), so the input must always be two-side.
        type_embedding_nei = type_embedding.reshape(1, padding_ntypes, -1).expand(
            padding_ntypes, padding_ntypes, -1
        )
        type_embedding_center = type_embedding.reshape(
            padding_ntypes, 1, -1
        ).expand(padding_ntypes, padding_ntypes, -1)
        two_side_type_embedding = torch.cat(
            [type_embedding_nei, type_embedding_center], dim=-1
        )
        two_side_type_embedding = two_side_type_embedding.reshape(
            -1, two_side_type_embedding.shape[-1]
        )

        wbs = [get_filter_type_weight(apumd_cfg.weight, ll) for ll in range(1, 5)]
        dic_ph["gt"] = (
            self.build_embedding_net(two_side_type_embedding, wbs) + self.shift_Gt
        )
        return dic_ph

    def run_t2g(self) -> dict:
        r"""Run t2g graph."""
        dic_ph = self.build_t2g()
        return {
            "t_ebd": dic_ph["t_ebd"].detach().numpy(),
            "gt": dic_ph["gt"].detach().numpy(),
        }

    def build_embedding_net(
        self,
        xx: torch.Tensor,
        wbs: list[tuple],
        activation_fn=torch.tanh,
    ) -> torch.Tensor:
        r"""Build embedding network."""
        for ll in range(len(wbs)):
            w, b, t = wbs[ll]
            if (w is None) or (b is None):
                break
            w = torch.tensor(np.float64(w), dtype=torch.float64)
            b = torch.tensor(np.float64(b), dtype=torch.float64)
            if activation_fn is None:
                hidden = torch.matmul(xx, w) + b
            else:
                hidden = activation_fn(torch.matmul(xx, w) + b)
            shw = w.shape
            if shw[1] == shw[0]:
                if t is None:
                    xx = xx + hidden
                else:
                    xx = xx + hidden * np.float64(t)
            elif shw[1] == shw[0] * 2:
                if t is None:
                    xx = torch.cat([xx, xx], 1) + hidden
                else:
                    xx = torch.cat([xx, xx], 1) + hidden * np.float64(t)
            else:
                xx = hidden
        return xx

    def build_davg_dstd(self) -> dict:
        ntype = apumd_cfg.dscp["ntype"]
        davg, dstd = get_normalize(apumd_cfg.weight)
        return {
            "davg_opp": np.array([-davg[tt, 0:4] for tt in range(ntype)]),
            "dstd_inv": np.array([1.0 / dstd[tt, 0:4] for tt in range(ntype)]),
        }


def mapt(
    *,
    apumd_config: Optional[str] = "apumd/config.npy",
    apumd_weight: Optional[str] = "apumd/weight.npy",
    apumd_map: Optional[str] = "apumd/map.npy",
    **kwargs,
) -> None:
    """Build APUMD mapping table."""
    map_obj = MapTable(apumd_config, apumd_weight, apumd_map)
    map_obj.build_map()
