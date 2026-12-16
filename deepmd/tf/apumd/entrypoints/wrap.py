# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import logging
from typing import (
    Optional,
)

import numpy as np

from deepmd.tf.env import (
    op_module,
    tf,
)
from deepmd.tf.apumd.data.data import (
    jdata_sys,
)
from deepmd.tf.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.tf.apumd.utils.encode import (
    Encode,
)
from deepmd.tf.apumd.utils.fio import (
    FioBin,
    FioTxt,
)
from deepmd.tf.apumd.utils.network import (
    get_sess,
)
from deepmd.tf.apumd.utils.weight import (
    get_fitnet_weight,
    get_type_weight,
)
from deepmd.tf.utils.sess import (
    run_sess,
)

log = logging.getLogger(__name__)


class Wrap:
    r"""Generate the binary model file (model.pb).

    the model file can be use to run the APUMD with lammps
    the pair style need set as:

    .. code-block:: lammps

        pair_style apu model.pb
        pair_coeff * *

    Parameters
    ----------
    config_file
        input file name
        an .npy file containing the configuration information of APUMD model
    weight_file
        input file name
        an .npy file containing the weights of APUMD model
    map_file
        input file name
        an .npy file containing the mapping tables of APUMD model
    model_file
        output file name
        an .pb file containing the model using in the APUMD

    References
    ----------
    DOI: 10.1038/s41524-022-00773-z
    """

    def __init__(
        self, config_file: str, weight_file: str, map_file: str, model_file: str
    ) -> None:
        self.config_file = config_file
        self.weight_file = weight_file
        self.map_file = map_file
        self.model_file = model_file
        # init according to local file
        loc_config = np.load(config_file,allow_pickle=True)
        loc_version = loc_config[0]['ctrl']['VERSION']
        loc_sub_version = loc_config[0]['ctrl']['SUB_VERSION']
        apumd_cfg.init_config_by_version(loc_version, loc_sub_version)
        jdata = apumd_cfg.jdata_deepmd_input["apumd"]
        jdata["config_file"] = config_file
        jdata["weight_file"] = weight_file
        jdata["map_file"] = map_file
        jdata["enable"] = True
        jdata["numb_fparam"] = apumd_cfg.numb_fparam
        apumd_cfg.init_from_jdata(jdata)

    def wrap(self) -> None:
        e = Encode()
        # cfg
        bcfg = self.wrap_dscp()
        # split data with {nbit} bits per row
        hcfg = e.bin2hex(e.split_bin(bcfg, 72))
        # the data must bigger than 128
        hcfg = e.extend_list(hcfg, 128 if len(hcfg) < 128 else len(hcfg))

        # bfps & bbps
        bfps, bbps = self.wrap_fitn()
        hfps = e.bin2hex(e.split_bin(bfps, 72))
        hbps = e.bin2hex(e.split_bin(bbps, 72))

        # bswt, bdsw, bfea, bgra
        bswt, bdsw, bfea, bgra = self.wrap_map()
        hswt = e.bin2hex(bswt)
        hdsw = e.bin2hex(bdsw)
        hfea = e.bin2hex(bfea)
        hgra = e.bin2hex(bgra)

        # bstd, bgtt, bavc
        bstd, bgtt, bavc = self.wrap_lut()
        hstd = e.bin2hex(bstd)
        hgtt = e.bin2hex(bgtt)
        havc = e.bin2hex(bavc)
        
        # fparam
        bfpa = self.wrap_fparam()
        hfpa = e.bin2hex(bfpa)

        # extend data according to the number of bits per row of BRAM        
        keys = "cfg fps bps swt dsw std fea gra gtt avc".split()
        datas = [hcfg, hfps, hbps, hswt, hdsw, hstd, hfea, hgra, hgtt, havc]
        nhs = []
        nws = []
        for ii in range(len(datas)):
            k = keys[ii]
            d = datas[ii]
            h, w, d = self.wrap_dat(d, k)
            nhs.append(h)
            nws.append(w)
            datas[ii] = d
        # update h & w of apumd_cfg
        apumd_cfg.size["NH_DATA"] = nhs
        apumd_cfg.size["NW_DATA"] = nws
        apumd_cfg.save(apumd_cfg.config_file)
        head = self.wrap_head(nhs, nws)
        # output model
        hs = [*head]
        for d in datas:
            hs.extend(d)
        
        #
        hs.extend(self.wrap_dat_extend(hfpa, 'fparam'))

        FioBin().save(self.model_file, hs)
        log.info("APUMD: finish wrapping model file")

    def wrap_dat(self, d, k=""):
        e = Encode()
        nbit = 32
        #
        h = len(d)
        w = len(d[0])  # nhex
        w4 = w * 4  # nbit
        #
        w_full = np.ceil(w4 / nbit) * nbit
        d = e.extend_hex(d, w_full)
        # DEVELOP_DEBUG
        if jdata_sys["debug"]:
            log.info("%s: %d x % d bit" % (k, h, w * 4))
            FioTxt().save("apumd/wrap/h%s.txt" % (k), d)
        return h, w, d

    def wrap_dat_extend(self, d, k):
        nbit = apumd_cfg.nbit
        NBIT_MODEL_HEAD = nbit["NBIT_MODEL_HEAD"]
        k2c = {
            "fparam":1
        }
        #
        c = k2c[k]
        h, w, d = self.wrap_dat(d, k)
        #
        e = Encode()
        bs = []
        bs.append(e.dec2bin(c, NBIT_MODEL_HEAD)[0])
        bs.append(e.dec2bin(h, NBIT_MODEL_HEAD)[0])
        bs.append(e.dec2bin(w, NBIT_MODEL_HEAD)[0])
        hs = e.bin2hex(bs)
        hs.extend(d)
        return hs


    def wrap_head(self, nhs, nws):
        r"""Wrap the head information.

        version
        nhead
        nheight
        nwidth
        rcut       cut-off radius
        ntype      number of atomic species
        nnei       number of neighbors
        atom_ener  atom bias energy
        ener_fact  factor for atom_ener
        """
        nbit = apumd_cfg.nbit
        ctrl = apumd_cfg.ctrl
        dscp = apumd_cfg.dscp
        fitn = apumd_cfg.fitn
        weight = apumd_cfg.weight
        VERSION = ctrl["VERSION"]
        SUB_VERSION = ctrl["SUB_VERSION"]
        PATCH_VERSION = ctrl["PATCH_VERSION"]
        MAX_NNEI = ctrl["MAX_NNEI"]
        nhead = 128
        NBIT_MODEL_HEAD = nbit["NBIT_MODEL_HEAD"]
        NBIT_FIXD_FL = nbit["NBIT_FIXD_FL"]
        rcut = dscp["rcut"]
        ntype = dscp["ntype"]
        SEL = dscp["SEL"]

        bs = ""
        e = Encode()
        # version
        vv = VERSION + 2**8 * SUB_VERSION + 2**16 * PATCH_VERSION
        bs = e.dec2bin(vv, NBIT_MODEL_HEAD)[0] + bs
        # nhead
        bs = e.dec2bin(nhead, NBIT_MODEL_HEAD)[0] + bs
        # height
        for n in nhs:
            bs = e.dec2bin(n, NBIT_MODEL_HEAD)[0] + bs
        # width
        for n in nws:
            bs = e.dec2bin(n, NBIT_MODEL_HEAD)[0] + bs
        # rcut
        RCUT = e.qr(rcut, NBIT_FIXD_FL)
        bs = e.dec2bin(RCUT, NBIT_MODEL_HEAD)[0] + bs
        # ntype
        bs = e.dec2bin(ntype, NBIT_MODEL_HEAD)[0] + bs
        # nnei
        bs = e.dec2bin(SEL, NBIT_MODEL_HEAD)[0] + bs
        # atom_ener
        # fix the bug: the different energy between qnn and lammps
        if "t_bias_atom_e" in weight.keys():
            atom_ener = weight["t_bias_atom_e"]
        else:
            atom_ener = [0] * 32
        atom_ener_shift = []
        nlayer_fit = fitn["nlayer_fit"]
        for tt in range(ntype):
            w, b, _idt = get_fitnet_weight(weight, 0, nlayer_fit - 1, nlayer_fit)
            shift = atom_ener[tt] + b[0]
            atom_ener_shift.append(shift)
        atom_ener_shift = np.array(atom_ener_shift)
        max_ea = np.ceil(np.log2(np.max(np.abs(atom_ener_shift))))
        max_ea = np.max([max_ea + NBIT_FIXD_FL - NBIT_MODEL_HEAD + 1, 0])
        atom_ener_shift = atom_ener_shift / 2**max_ea
        for shift in atom_ener_shift:
            SHIFT = e.qr(shift, NBIT_FIXD_FL)
            bs = e.dec2bin(SHIFT, NBIT_MODEL_HEAD, signed=True)[0] + bs
        bs = e.dec2bin(max_ea, NBIT_MODEL_HEAD, signed=True)[0] + bs
        # extend
        hs = e.bin2hex(bs)
        hs = e.extend_hex(hs, NBIT_MODEL_HEAD * nhead)
        return hs

    def wrap_dscp(self):
        r"""Wrap the configuration of descriptor.

        version 1:
            [NBIT_IDX_S2G-1:0] SHIFT_IDX_S2G
            [NBIT_FLTE-1:0] NEXPO_DIV_NI
        """
        dscp = apumd_cfg.dscp
        nbit = apumd_cfg.nbit
        mapt = apumd_cfg.map

        bs = ""
        e = Encode()

        NBIT_IDX_S2G = nbit["NBIT_IDX_S2G"]
        NBIT_FLTE = nbit["NBIT_FLTE"]
        NIX = dscp["NIX"]
        # shift_idx_s2g
        x_st, x_ed, x_dt, N0, N1 = mapt["cfg_s2g"][0]
        shift_idx_s2g = int(np.round(-x_st / x_dt))
        bs = e.dec2bin(shift_idx_s2g, NBIT_IDX_S2G)[0] + bs
        # NI
        ln2_NIX = -int(np.log2(NIX))
        bs = e.dec2bin(ln2_NIX, NBIT_FLTE, signed=True)[0] + bs
        return bs

    def wrap_fitn(self):
        r"""Wrap the weights of fitting net.

        w weight
        b bias
        """
        dscp = apumd_cfg.dscp
        fitn = apumd_cfg.fitn
        weight = apumd_cfg.weight
        nbit = apumd_cfg.nbit
        ctrl = apumd_cfg.ctrl

        ntype = 1
        ntype_max = 1

        nlayer_fit = fitn["nlayer_fit"]
        NNODE_FITS = fitn["NNODE_FITS"]

        NBIT_FIT_DATA = nbit["NBIT_FIT_DATA"]
        NBIT_FIT_DATA_FL = nbit["NBIT_FIT_DATA_FL"]
        NBIT_FIT_WEIGHT = nbit["NBIT_FIT_WEIGHT"]
        NBIT_FIT_DISP = nbit["NBIT_FIT_DISP"]
        NBIT_FIT_WXDB = nbit["NBIT_FIT_WXDB"]
        NSTDM = ctrl["NSTDM"]
        NSEL = ctrl["NSEL"]

        # encode all parameters
        bb, bdr, bdc, bwr, bwc = [], [], [], [], []
        for ll in range(nlayer_fit):
            bbt, bdrt, bdct, bwrt, bwct = [], [], [], [], []
            for tt in range(ntype_max):
                # get parameters: weight and bias
                if tt < ntype:
                    w, b, _idt = get_fitnet_weight(weight, tt, ll, nlayer_fit)
                else:
                    w, b, _idt = get_fitnet_weight(weight, 0, ll, nlayer_fit)
                    w = w * 0
                    b = b * 0
                # restrict the shift value of energy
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
        #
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
                    # fp
                    bfp += [
                        bwc[ll][tt][sr * nrs + rr][cc]
                        for rr in range(nrs)
                        for cc in range(nc)
                    ]
                    bfp += [bdc[ll][tt][sc * ncs * 0 + cc] for cc in range(ncs)]
                    bfp += [bb[ll][tt][sc * ncs * 0 + cc] for cc in range(ncs)]
                    # bp
                    bbp += [
                        bwc[ll][tt][sr * nrs + rr][cc]
                        for rr in range(nrs)
                        for cc in range(nc)
                    ]
                    bbp += [''.join([bdc[ll][tt][sc * ncs * 0 + cc] for cc in range(ncs)]*numdata)] # fix bug-adjust to multi data
                    bbp += [bb[ll][tt][sc * ncs * 0 + cc] for cc in range(ncs)]
                else:
                    # fp
                    bfp += [
                        bwc[ll][tt][rr][sc * ncs + cc]
                        for cc in range(ncs)
                        for rr in range(nr)
                    ]
                    bfp += [bdc[ll][tt][sc * ncs + cc] for cc in range(ncs)]
                    bfp += [bb[ll][tt][sc * ncs + cc] for cc in range(ncs)]
                    # bp
                    bbp += [
                        bwr[ll][tt][sr * nrs + rr][cc]
                        for rr in range(nrs)
                        for cc in range(nc)
                    ]
                    bbp += [bdr[ll][tt][sr * nrs + rr] for rr in range(nrs)]
                    # bbp += [bb[ll][tt][sr * nrs + rr] for rr in range(nrs)]
                    # bbp += [bdr[ll][tt][sc * ncs + cc] for cc in range(ncs)]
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
        r"""weight: weights of fittingNet
        NBIT_DISP: nbits of exponent of weight max value
        NBIT_WEIGHT: nbits of mantissa of weights.
        """
        NBIT_WEIGHT_FL = NBIT_WEIGHT - 2
        sh = weight.shape
        nr, nc = sh[0], sh[1]
        nrs = np.zeros(nr)
        ncs = np.zeros(nc)
        wrs = np.zeros([nr, nc])
        wcs = np.zeros([nr, nc])
        e = Encode()
        # row
        for ii in range(nr):
            wi = weight[ii, :]
            wi, expo_max = e.norm_expo(wi, NBIT_WEIGHT_FL, 0)
            nrs[ii] = expo_max
            wrs[ii, :] = wi
        # column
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
        r"""Wrap the mapping table of embedding network."""
        dscp = apumd_cfg.dscp
        maps = apumd_cfg.map
        nbit = apumd_cfg.nbit

        M1 = dscp["M1"]
        NBIT_FLTE = nbit["NBIT_FLTE"]
        NBIT_FLTF = nbit["NBIT_FLTF"]
        ntype = 1
        ntype_max = 1

        e = Encode()
        # get mapt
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

            swts.append(copy.deepcopy(swt))
            dsws.append(copy.deepcopy(dsw))
            feas.append(copy.deepcopy(fea))
            gras.append(copy.deepcopy(gra))
        mapts = [swts, dsws, feas, gras]
        # k = 2**23
        # reshape
        ndim = [3, 3, M1, M1]
        bss = []
        for ii in range(len(mapts)):
            nd = ndim[ii]
            d = mapts[ii]
            d = np.reshape(d, [-1, nd, 4])
            d1 = np.reshape(d[:, :, 0:2], [-1, nd * 2])
            d2 = np.reshape(d[:, :, 2:4], [-1, nd * 2])
            d = np.concatenate([d1, d2], axis=1)
            #
            bs = e.flt2bin(d, NBIT_FLTE, NBIT_FLTF)
            bss.append(bs)
        (
            bswt,
            bdsw,
            bfea,
            bgra,
        ) = bss
        return bswt, bdsw, bfea, bgra

    def wrap_lut(self):
        r"""Wrap the LUT."""
        dscp = apumd_cfg.dscp
        fitn = apumd_cfg.fitn
        maps = apumd_cfg.map
        nbit = apumd_cfg.nbit
        weight = apumd_cfg.weight

        M1 = dscp["M1"]
        ntype = dscp["ntype"]
        ntype_max = dscp["ntype_max"]
        NBIT_FLTE = nbit["NBIT_FLTE"]
        NBIT_FLTF = nbit["NBIT_FLTF"]
        NBIT_DATA = apumd_cfg.nbit["NBIT_FIT_DATA"]
        NBIT_WXDB = apumd_cfg.nbit["NBIT_FIT_WXDB"]
        NBIT_DATA_FL = apumd_cfg.nbit["NBIT_FIT_DATA_FL"]

        e = Encode()
        # avg & std
        d_avg = maps["davg_opp"]
        d_std = maps["dstd_inv"]
        # d2 = np.zeros([ntype_max, 3])
        d2 = np.zeros([ntype_max, 4])
        for ii in range(ntype):
            d2[ii, 0] = d_avg[ii, 0]
            d2[ii, 1] = d_std[ii, 0]
            d2[ii, 2] = d_std[ii, 1]
        bstd = e.flt2bin(d2, NBIT_FLTE, NBIT_FLTF)
        # gtt
        d = maps["gt"]
        d2 = np.zeros([ntype_max**2, M1])
        for ii in range(ntype):
            for jj in range(ntype):
                _d = d[ii * (ntype + 1) + jj]
                _d = np.reshape(_d, [-1, 2])
                _d = np.concatenate([_d[:, 0], _d[:, 1]], axis=0)
                d2[ii * ntype_max + jj] = _d
        bgtt = e.flt2bin(d2, NBIT_FLTE, NBIT_FLTF)
        # avc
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
    
    def wrap_fparam(self):
        r"""Wrap the LUT."""
        weight = apumd_cfg.weight
        if apumd_cfg.numb_fparam > 0:
            d_avg = weight["fitting_attr.t_fparam_avg"][0]
            d_istd = weight["fitting_attr.t_fparam_istd"][0]
            d_w = weight["layer_0.fweight"]
        else:
            d_avg = 0.0
            d_istd = 0.0
            d_w = np.zeros([apumd_cfg.numb_fparam, apumd_cfg.net_size])
        d_w = np.reshape(d_w, [-1])

        e = Encode()
        d = [d_avg, d_istd] + [dd for dd in d_w]
        d = [np.float64(dd) for dd in d]
        bfpa = e.flt2bin_ieee(d)

        return bfpa


def wrap(
    *,
    apumd_config: Optional[str] = "apumd/config.npy",
    apumd_weight: Optional[str] = "apumd/weight.npy",
    apumd_map: Optional[str] = "apumd/map.npy",
    apumd_model: Optional[str] = "apumd/model.pb",
    **kwargs,
) -> None:
    wrapObj = Wrap(apumd_config, apumd_weight, apumd_map, apumd_model)
    wrapObj.wrap()
