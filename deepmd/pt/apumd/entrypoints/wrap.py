# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import annotations

import logging

import numpy as np
import torch

from deepmd.pt.apumd.data.data import (
    jdata_deepmd_input,
    jdata_deepmd_input_v1_ni256,
    jdata_sys,
)
from deepmd.pt.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.pt.apumd.utils.encode import (
    Encode,
)
from deepmd.pt.apumd.utils.fio import (
    FioBin,
    FioTxt,
)
from deepmd.pt.apumd.utils.network import (
    map_flt_apumd,
)
from deepmd.pt.apumd.utils.weight import (
    get_fitnet_weight,
    get_type_weight,
)

log = logging.getLogger(__name__)


class Wrap:
    r"""Generate the binary model file (model.pb) for APUMD."""

    def __init__(
        self, config_file: str, weight_file: str, map_file: str, model_file: str
    ) -> None:
        self.config_file = config_file
        self.weight_file = weight_file
        self.map_file = map_file
        self.model_file = model_file

        loc_config = np.load(config_file, allow_pickle=True)
        loc_version = int(loc_config[0].get("ctrl", {}).get("VERSION", 0))
        loc_nstdm = int(loc_config[0].get("ctrl", {}).get("NSTDM", 32))
        if loc_version == 1:
            jdata = jdata_deepmd_input_v1_ni256["apumd"].copy()
        else:
            jdata = jdata_deepmd_input["apumd"].copy()
        jdata["device"] = "vu13p" if loc_nstdm == 32 else 64
        jdata["config_file"] = config_file
        jdata["weight_file"] = weight_file
        jdata["map_file"] = map_file
        jdata["enable"] = True

        apumd_cfg.init_from_jdata(jdata)
        self._cfg_u2s = torch.tensor(
            np.array([np.float64(v) for vs in apumd_cfg.map["cfg_u2s"] for v in vs]),
            dtype=torch.float64,
        )
        self._cfg_s2g = torch.tensor(
            np.array([np.float64(v) for vs in apumd_cfg.map["cfg_s2g"] for v in vs]),
            dtype=torch.float64,
        )
        self._s_tables = [
            torch.tensor(apumd_cfg.map["s"][ii], dtype=torch.float64)
            for ii in range(len(apumd_cfg.map["s"]))
        ]
        self._g_tables = [
            torch.tensor(apumd_cfg.map["g"][ii], dtype=torch.float64)
            for ii in range(len(apumd_cfg.map["g"]))
        ]
        self._zero_s_tables = [torch.zeros_like(t) for t in self._s_tables]
        self._zero_g_tables = [torch.zeros_like(t) for t in self._g_tables]
        # Reuse scalar input tensors in wrap_dscp v0 path to reduce Python/allocator overhead.
        self._x_s = torch.zeros((1, 1), dtype=torch.float64)
        self._x_g = torch.zeros((1, 1), dtype=torch.float64)

    def eval_s(self, r2_value: float, type_i: int) -> float:
        self._x_s[0, 0] = float(r2_value)
        y = map_flt_apumd(
            self._x_s,
            self._s_tables[type_i],
            self._zero_s_tables[type_i],
            self._cfg_u2s,
        )
        return float(y.reshape(-1)[0].item())

    def eval_g(self, s_value: float, type_j: int) -> np.ndarray:
        self._x_g[0, 0] = float(s_value)
        y = map_flt_apumd(
            self._x_g,
            self._g_tables[type_j],
            self._zero_g_tables[type_j],
            self._cfg_s2g,
        )
        return y.reshape(-1).detach().cpu().numpy()

    def wrap(self) -> None:
        e = Encode()
        bcfg = self.wrap_dscp()
        hcfg = e.bin2hex(e.split_bin(bcfg, 72))
        hcfg = e.extend_list(hcfg, 128 if len(hcfg) < 128 else len(hcfg))

        bfps, bbps = self.wrap_fitn()
        hfps = e.bin2hex(e.split_bin(bfps, 72))
        hbps = e.bin2hex(e.split_bin(bbps, 72))

        bswt, bdsw, bfea, bgra = self.wrap_map()
        hswt = e.bin2hex(bswt)
        hdsw = e.bin2hex(bdsw)
        hfea = e.bin2hex(bfea)
        hgra = e.bin2hex(bgra)

        if apumd_cfg.version == 1:
            bstd, bgtt, bavc = self.wrap_lut()
            hstd = e.bin2hex(bstd)
            hgtt = e.bin2hex(bgtt)
            havc = e.bin2hex(bavc)

        nbit = 32
        keys = "cfg fps bps swt dsw std fea gra gtt avc".split()
        datas = [hcfg, hfps, hbps, hswt, hdsw, hstd, hfea, hgra, hgtt, havc]
        nhs = []
        nws = []
        for ii, d in enumerate(datas):
            k = keys[ii]
            h = len(d)
            w = len(d[0])
            w4 = w * 4
            nhs.append(h)
            nws.append(w)
            w_full = int(np.ceil(w4 / nbit) * nbit)
            d = e.extend_hex(d, w_full)
            if jdata_sys.get("debug", False):
                log.info("%s: %d x %d bit", k, h, w * 4)
                FioTxt().save(f"apumd/wrap/h{k}.txt", d)
            datas[ii] = d
        apumd_cfg.size["NH_DATA"] = nhs
        apumd_cfg.size["NW_DATA"] = nws
        apumd_cfg.save(apumd_cfg.config_file)
        head = self.wrap_head(nhs, nws)
        hs = [*head]
        for d in datas:
            hs.extend(d)
        FioBin().save(self.model_file, hs)
        log.info("APUMD: finish wrapping model file")

    def wrap_head(self, nhs, nws):
        nbit = apumd_cfg.nbit
        ctrl = apumd_cfg.ctrl
        dscp = apumd_cfg.dscp
        fitn = apumd_cfg.fitn
        weight = apumd_cfg.weight
        VERSION = ctrl.get("VERSION", apumd_cfg.version)
        SUB_VERSION = ctrl.get("SUB_VERSION", 0)
        MAX_NNEI = ctrl.get("MAX_NNEI", dscp.get("NIDP", dscp.get("NIX", 0)))
        nhead = 128
        NBIT_MODEL_HEAD = nbit["NBIT_MODEL_HEAD"]
        NBIT_FIXD_FL = nbit["NBIT_FIXD_FL"]
        rcut = dscp["rcut"]
        ntype = dscp["ntype"]
        SEL = dscp["SEL"]

        bs = ""
        e = Encode()
        vv = VERSION + 256 * SUB_VERSION + 256 * 256 * MAX_NNEI
        bs = e.dec2bin(vv, NBIT_MODEL_HEAD)[0] + bs
        bs = e.dec2bin(nhead, NBIT_MODEL_HEAD)[0] + bs
        for n in nhs:
            bs = e.dec2bin(n, NBIT_MODEL_HEAD)[0] + bs
        for n in nws:
            bs = e.dec2bin(n, NBIT_MODEL_HEAD)[0] + bs
        RCUT = e.qr(rcut, NBIT_FIXD_FL)
        bs = e.dec2bin(RCUT, NBIT_MODEL_HEAD)[0] + bs
        bs = e.dec2bin(ntype, NBIT_MODEL_HEAD)[0] + bs
        if VERSION == 0:
            for tt in range(ntype):
                bs = e.dec2bin(SEL[tt], NBIT_MODEL_HEAD)[0] + bs
        if VERSION == 1:
            bs = e.dec2bin(SEL, NBIT_MODEL_HEAD)[0] + bs
        if "t_bias_atom_e" in weight.keys():
            atom_ener = weight["t_bias_atom_e"]
        else:
            atom_ener = [0] * 32
        atom_ener_shift = []
        nlayer_fit = fitn["nlayer_fit"]
        if VERSION == 0:
            for tt in range(ntype):
                _w, b, _idt = get_fitnet_weight(weight, tt, nlayer_fit - 1, nlayer_fit)
                atom_ener_shift.append(atom_ener[tt] + b[0])
        if VERSION == 1:
            for tt in range(ntype):
                _w, b, _idt = get_fitnet_weight(weight, 0, nlayer_fit - 1, nlayer_fit)
                atom_ener_shift.append(atom_ener[tt] + b[0])
        atom_ener_shift = np.array(atom_ener_shift)
        max_ea = np.ceil(np.log2(np.max(np.abs(atom_ener_shift))))
        max_ea = np.max([max_ea + NBIT_FIXD_FL - NBIT_MODEL_HEAD + 1, 0])
        atom_ener_shift = atom_ener_shift / 2**max_ea
        for shift in atom_ener_shift:
            SHIFT = e.qr(shift, NBIT_FIXD_FL)
            bs = e.dec2bin(SHIFT, NBIT_MODEL_HEAD, signed=True)[0] + bs
        bs = e.dec2bin(max_ea, NBIT_MODEL_HEAD, signed=True)[0] + bs
        hs = e.bin2hex(bs)
        hs = e.extend_hex(hs, NBIT_MODEL_HEAD * nhead)
        return hs

    def wrap_dscp(self):
        dscp = apumd_cfg.dscp
        nbit = apumd_cfg.nbit
        mapt = apumd_cfg.map

        bs = ""
        e = Encode()

        if apumd_cfg.version == 1:
            NBIT_IDX_S2G = nbit["NBIT_IDX_S2G"]
            NBIT_FLTE = nbit["NBIT_FLTE"]
            NBIT_NSTEP = nbit.get("NBIT_NSTEP", 8)
            NIX = dscp["NIX"]
            x_st, _x_ed, x_dt, _N0, _N1 = mapt["cfg_s2g"][0]
            shift_idx_s2g = int(np.round(-x_st / x_dt))
            bs = e.dec2bin(shift_idx_s2g, NBIT_IDX_S2G)[0] + bs
            ln2_NIX = -int(np.log2(NIX))
            bs = e.dec2bin(ln2_NIX, NBIT_FLTE, signed=True)[0] + bs
            nstep = dscp.get("NSTEP", 32)
            bs = e.dec2bin(nstep, NBIT_NSTEP)[0] + bs
        return bs

    def wrap_fitn(self):
        dscp = apumd_cfg.dscp
        fitn = apumd_cfg.fitn
        weight = apumd_cfg.weight
        nbit = apumd_cfg.nbit
        ctrl = apumd_cfg.ctrl

        if apumd_cfg.version == 1:
            ntype = 1
            ntype_max = 1

        nlayer_fit = fitn["nlayer_fit"]
        NNODE_FITS = fitn["NNODE_FITS"]

        NBIT_FIT_DATA_FL = nbit["NBIT_FIT_DATA_FL"]
        NBIT_FIT_WEIGHT = nbit["NBIT_FIT_WEIGHT"]
        NBIT_FIT_DISP = nbit["NBIT_FIT_DISP"]
        NBIT_FIT_WXDB = nbit["NBIT_FIT_WXDB"]
        NSTDM = ctrl["NSTDM"]
        NSEL = ctrl["NSEL"]

        bb, bdr, bdc, bwr, bwc = [], [], [], [], []
        for ll in range(nlayer_fit):
            bbt, bdrt, bdct, bwrt, bwct = [], [], [], [], []
            for tt in range(ntype_max):
                if tt < ntype:
                    w, b, _idt = get_fitnet_weight(weight, tt, ll, nlayer_fit)
                else:
                    w, b, _idt = get_fitnet_weight(weight, 0, ll, nlayer_fit)
                    w = w * 0
                    b = b * 0
                if ll == (nlayer_fit - 1):
                    b = b * 0
                bbi = self.wrap_bias(b, NBIT_FIT_WXDB, NBIT_FIT_DATA_FL)
                bdri, bdci, bwri, bwci = self.wrap_weight(
                    w, NBIT_FIT_DISP, NBIT_FIT_WEIGHT
                )
                bbt.append(bbi)
                bdrt.append(bdri)
                bdct.append(bdci)
                bwrt.append(bwri)
                bwct.append(bwci)
            bb.append(bbt)
            bdr.append(bdrt)
            bdc.append(bdct)
            bwr.append(bwrt)
            bwc.append(bwct)
        bfps, bbps = [], []
        numdata = 4 if NSTDM == 32 else 2
        for ss in range(NSEL):
            tt = ss // NSTDM
            sc = ss % NSTDM
            sr = ss % NSTDM
            bfp, bbp = [], []
            for ll in range(nlayer_fit):
                nr = NNODE_FITS[ll]
                nc = NNODE_FITS[ll + 1]
                nrs = int(np.ceil(nr / NSTDM))
                ncs = int(np.ceil(nc / NSTDM))
                if nc == 1:
                    bfp += [
                        bwc[ll][tt][sr * nrs + rr][cc]
                        for rr in range(nrs)
                        for cc in range(nc)
                    ]
                    bfp += [bdc[ll][tt][sc * ncs * 0 + cc] for cc in range(ncs)]
                    bfp += [bb[ll][tt][sc * ncs * 0 + cc] for cc in range(ncs)]
                    bbp += [
                        bwc[ll][tt][sr * nrs + rr][cc]
                        for rr in range(nrs)
                        for cc in range(nc)
                    ]
                    bbp += [
                        "".join(
                            [bdc[ll][tt][sc * ncs * 0 + cc] for cc in range(ncs)]
                            * numdata
                        )
                    ]
                    bbp += [bb[ll][tt][sc * ncs * 0 + cc] for cc in range(ncs)]
                else:
                    bfp += [
                        bwc[ll][tt][rr][sc * ncs + cc]
                        for cc in range(ncs)
                        for rr in range(nr)
                    ]
                    bfp += [bdc[ll][tt][sc * ncs + cc] for cc in range(ncs)]
                    bfp += [bb[ll][tt][sc * ncs + cc] for cc in range(ncs)]
                    bbp += [
                        bwr[ll][tt][sr * nrs + rr][cc]
                        for rr in range(nrs)
                        for cc in range(nc)
                    ]
                    bbp += [bdr[ll][tt][sc * ncs + cc] for cc in range(ncs)]
                    bbp += [bb[ll][tt][sc * ncs + cc] for cc in range(ncs)]
            bfps.append("".join(bfp[::-1]))
            bbps.append("".join(bbp[::-1]))
        return bfps, bbps

    def wrap_bias(self, bias, NBIT_DATA, NBIT_DATA_FL):
        e = Encode()
        bias = e.qr(bias, NBIT_DATA_FL)
        Bs = e.dec2bin(bias, NBIT_DATA, True)
        return Bs

    def wrap_weight(self, weight, NBIT_DISP, NBIT_WEIGHT):
        NBIT_WEIGHT_FL = NBIT_WEIGHT - 2
        nr, nc = weight.shape
        nrs = np.zeros(nr)
        ncs = np.zeros(nc)
        wrs = np.zeros([nr, nc])
        wcs = np.zeros([nr, nc])
        e = Encode()
        for ii in range(nr):
            wi = weight[ii, :]
            wi, expo_max = e.norm_expo(wi, NBIT_WEIGHT_FL, 0)
            nrs[ii] = expo_max
            wrs[ii, :] = wi
        for ii in range(nc):
            wi = weight[:, ii]
            wi, expo_max = e.norm_expo(wi, NBIT_WEIGHT_FL, 0)
            ncs[ii] = expo_max
            wcs[:, ii] = wi
        NRs = e.dec2bin(nrs, NBIT_DISP)
        NCs = e.dec2bin(ncs, NBIT_DISP)
        wrs = e.qr(wrs, NBIT_WEIGHT_FL)
        WRs = e.dec2bin(wrs, NBIT_WEIGHT, True)
        WRs = [[WRs[nc * rr + cc] for cc in range(nc)] for rr in range(nr)]
        wcs = e.qr(wcs, NBIT_WEIGHT_FL)
        WCs = e.dec2bin(wcs, NBIT_WEIGHT, True)
        WCs = [[WCs[nc * rr + cc] for cc in range(nc)] for rr in range(nr)]
        return NRs, NCs, WRs, WCs

    def wrap_map(self):
        dscp = apumd_cfg.dscp
        maps = apumd_cfg.map
        nbit = apumd_cfg.nbit

        M1 = dscp["M1"]
        NBIT_FLTE = nbit["NBIT_FLTE"]
        NBIT_FLTF = nbit["NBIT_FLTF"]

        if apumd_cfg.version == 1:
            ntype = 1
            ntype_max = 1

        e = Encode()
        swts = []
        dsws = []
        feas = []
        gras = []
        for tt in range(ntype_max):
            ttt = tt if tt < ntype else 0
            kkk = 1 if tt < ntype else 0
            swt = np.concatenate(
                [maps["s"][ttt], maps["h"][ttt], maps["k"][ttt]], axis=1
            )
            dsw = np.concatenate(
                [maps["s_grad"][ttt], maps["h_grad"][ttt], maps["k_grad"][ttt]],
                axis=1,
            )
            fea = maps["g"][ttt]
            gra = maps["g_grad"][ttt]
            swt *= kkk
            dsw *= kkk
            fea *= kkk
            gra *= kkk
            swts.append(swt.copy())
            dsws.append(dsw.copy())
            feas.append(fea.copy())
            gras.append(gra.copy())
        mapts = [swts, dsws, feas, gras]
        ndim = [3, 3, M1, M1]
        bss = []
        for ii in range(len(mapts)):
            nd = ndim[ii]
            d = mapts[ii]
            d = np.reshape(d, [-1, nd, 4])
            d1 = np.reshape(d[:, :, 0:2], [-1, nd * 2])
            d2 = np.reshape(d[:, :, 2:4], [-1, nd * 2])
            d = np.concatenate([d1, d2], axis=1)
            bs = e.flt2bin(d, NBIT_FLTE, NBIT_FLTF)
            bss.append(bs)
        bswt, bdsw, bfea, bgra = bss
        return bswt, bdsw, bfea, bgra

    def wrap_lut(self):
        dscp = apumd_cfg.dscp
        maps = apumd_cfg.map
        nbit = apumd_cfg.nbit
        weight = apumd_cfg.weight

        M1 = dscp["M1"]
        ntype = dscp["ntype"]
        ntype_max = dscp["ntype_max"]
        NBIT_FLTE = nbit["NBIT_FLTE"]
        NBIT_FLTF = nbit["NBIT_FLTF"]
        NBIT_WXDB = apumd_cfg.nbit["NBIT_FIT_WXDB"]
        NBIT_DATA_FL = apumd_cfg.nbit["NBIT_FIT_DATA_FL"]

        e = Encode()
        d_avg = maps["davg_opp"]
        d_std = maps["dstd_inv"]
        d2 = np.zeros([ntype_max, 4])
        for ii in range(ntype):
            d2[ii, 0] = d_avg[ii, 0]
            d2[ii, 1] = d_std[ii, 0]
            d2[ii, 2] = d_std[ii, 1]
        bstd = e.flt2bin(d2, NBIT_FLTE, NBIT_FLTF)
        d = maps["gt"]
        d2 = np.zeros([ntype_max**2, M1])
        for ii in range(ntype):
            for jj in range(ntype):
                _d = d[ii * (ntype + 1) + jj]
                _d = np.reshape(_d, [-1, 2])
                _d = np.concatenate([_d[:, 0], _d[:, 1]], axis=0)
                d2[ii * ntype_max + jj] = _d
        bgtt = e.flt2bin(d2, NBIT_FLTE, NBIT_FLTF)
        d = maps["t_ebd"]
        w = get_type_weight(weight, 0)
        nd = w.shape[1]
        d2 = np.zeros([ntype_max, nd])
        for ii in range(ntype):
            _d = d[ii]
            _d = np.reshape(_d, [1, -1])
            _d = np.matmul(_d, w)
            d2[ii] = _d
        d2 = e.qr(d2, NBIT_DATA_FL)
        bavc = e.dec2bin(d2, NBIT_WXDB, True)
        return bstd, bgtt, bavc


def wrap(
    *,
    apumd_config: str | None = "apumd/config.npy",
    apumd_weight: str | None = "apumd/weight.npy",
    apumd_map: str | None = "apumd/map.npy",
    apumd_model: str | None = "apumd/model.pb",
    **kwargs,
) -> None:
    wrap_obj = Wrap(apumd_config, apumd_weight, apumd_map, apumd_model)
    wrap_obj.wrap()
