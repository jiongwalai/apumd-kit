# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD config (v1 / vu13p only)."""

from __future__ import annotations

import math
import os

import numpy as np

from deepmd.pt.apumd.data.data import (
    jdata_deepmd_input,
)

NSTDM_VU13P = 32
NSTDM_M1_VU13P = 16


class _ApumdConfigBase:
    def __init__(self, jdata: dict) -> None:
        self.version = 1
        self.config = {}
        self.map = {}
        self.weight = {}
        self.size = {}
        self.save_path = "apumd/config.npy"
        self._device = "vu13p"
        self.dscp = {
            "ntype": 1,
            "ntypex": 1,
            "ntype_max": 32,
            "NIDP": 128,
            "M1": 32,
            "M2": 4,
            "NIX": 128,
            "SEL": 128,
            "dmin": 0.0,
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "rc_max": 8.0,
            "rc_min": 0.5,
            "smin": -2.0,
            "smax": 14.0,
        }
        self.fitn = {"nlayer_fit": 4, "NNODE_FITS": [128, 128, 128, 128, 1], "NTAVC": 8}
        self.nbit = {
            "NBIT_FLTD": 29,
            "NBIT_FLTS": 1,
            "NBIT_FLTE": 8,
            "NBIT_FLTF": 20,
            "NBIT_FLTM": 21,
            "NBIT_FLTH": 22,
            "NBIT_FIXD": 32,
            "NBIT_FIXD_FL": 23,
            "NBIT_SPE": 5,
            "NBIT_LST": 15,
            "NBIT_CRD": 32,
            "NBIT_CRD_FL": 24,
            "NBIT_CRD3": 96,
            "NBIT_ATOM": 101,
            "NBIT_ENE": 32,
            "NBIT_ENE_FL": 23,
            "NBIT_FRC": 32,
            "NBIT_FRC_FL": 19,
            "NBIT_VRL": 32,
            "NBIT_VRL_FL": 19,
            "NBIT_FIT_DATA": 27,
            "NBIT_FIT_DATA_FL": 23,
            "NBIT_FIT_SHORT_FL": 19,
            "NBIT_FIT_WEIGHT": 18,
            "NBIT_FIT_DISP": 3,
            "NBIT_FIT_WXDB": 29,
            "NBIT_SEL": 7,
            "NBIT_SPE_MAX": 8,
            "NBIT_LST_MAX": 16,
            "NBIT_ADDR": 32,
            "NBIT_SYS": 32,
            "NBIT_BYPASS_DATA": 32,
            "NBIT_CFG": 64,
            "NBIT_NET": 72,
            "NBIT_MODEL_HEAD": 32,
            "NBIT_NSTEP": 8,
            "NBIT_IDX_S2G": 9,
            "NBIT_NEIB": 8,
        }
        self.ctrl = {
            "VERSION": 1,
            "SUB_VERSION": 2,
            "MAX_NNEI": 256,
            "NSTDM": NSTDM_VU13P,
            "NSTDM_M1": NSTDM_M1_VU13P,
            "NSTDM_M2": 2,
            "NSTDM_M1X": 8,
            "NSEL": NSTDM_VU13P,
            "NSADV": NSTDM_VU13P + 1,
        }
        self.init_from_jdata(jdata)

    def init_from_jdata(self, jdata: dict) -> None:
        self.version = 1
        self.ctrl["VERSION"] = 1
        self.enable = bool(jdata.get("enable", False))
        self.quantize_descriptor = bool(jdata.get("quantize_descriptor", False))
        self.quantize_fitting_net = bool(jdata.get("quantize_fitting_net", False))
        self.restore_descriptor = bool(jdata.get("restore_descriptor", False))
        self.restore_fitting_net = bool(jdata.get("restore_fitting_net", False))
        self.map_file = jdata.get("map_file", "")
        self.config_file = jdata.get("config_file", "")
        self.weight_file = jdata.get("weight_file", "")
        self.max_nnei = int(jdata.get("max_nnei", self.dscp.get("NIDP", 128)))
        self.net_size = int(jdata.get("net_size", 128))
        self._device = "vu13p"

        _dscp_keys = {
            "sel": "sel",
            "rcut": "rcut",
            "rcut_smth": "rcut_smth",
            "neuron": "neuron",
            "axis_neuron": "axis_neuron",
            "attn": "attn",
            "attn_layer": "attn_layer",
            "attn_dotr": "attn_dotr",
            "attn_mask": "attn_mask",
            "type_one_side": "type_one_side",
            "tebd_input_mode": "tebd_input_mode",
            "smooth_type_embedding": "smooth_type_embedding",
            "tebd_dim": "tebd_dim",
        }
        for src_k, dst_k in _dscp_keys.items():
            if src_k in jdata:
                self.dscp[dst_k] = jdata[src_k]

        self.ctrl["NSTDM"] = NSTDM_VU13P
        self.ctrl["NSTDM_M1"] = NSTDM_M1_VU13P
        self.ctrl["NSTDM_M2"] = 2
        self.ctrl["NSTDM_M1X"] = 8
        self.ctrl["MAX_NNEI"] = 256
        self.ctrl["NSEL"] = NSTDM_VU13P
        self.ctrl["NSADV"] = NSTDM_VU13P + 1
        if self.max_nnei >= 256:
            self.nbit["NBIT_NEIB"] = 9

        if self.enable and self.map_file and os.path.isfile(self.map_file):
            self.map = self._load_npy_with_retry(self.map_file)
        if self.enable and self.weight_file and os.path.isfile(self.weight_file):
            self.weight = self._load_npy_with_retry(self.weight_file)
        if self.enable and self.config_file and os.path.isfile(self.config_file):
            self.config = self._load_npy_with_retry(self.config_file)
            self.dscp = self.config.get("dscp", self.dscp)
            self.fitn = self.config.get("fitn", self.fitn)
            self.nbit = self.config.get("nbit", self.nbit)
            self.ctrl = self.config.get("ctrl", self.ctrl)
            self.size = self.config.get("size", self.size)
            self.ctrl["VERSION"] = 1

    @staticmethod
    def _load_npy_with_retry(path: str, max_retries: int = 30, delay: float = 2.0):
        import time

        for attempt in range(max_retries):
            try:
                return np.load(path, allow_pickle=True)[0]
            except (EOFError, ValueError, OSError, Exception):
                if attempt == max_retries - 1:
                    raise
                time.sleep(delay)
        return np.load(path, allow_pickle=True)[0]

    def init_from_deepmd_input(self, jdata: dict) -> None:
        if "descriptor" in jdata:
            self.dscp.update(jdata["descriptor"])
        if "fitting_net" in jdata:
            self.fitn.update(jdata["fitting_net"])
        if jdata.get("type_map"):
            self.dscp["ntype"] = len(jdata["type_map"])
        self.dscp["ntypex"] = self.dscp.get("ntypex", self.dscp.get("ntype", 1))

        sel = self.dscp.get("sel", 256)
        if isinstance(sel, (int, float)):
            self.dscp["NIDP"] = int(sel)
            self.dscp["SEL"] = int(sel)
        neuron = self.dscp.get("neuron", [8, 16, 32])
        self.dscp["M1"] = neuron[-1] if neuron else self.dscp.get("M1", 32)
        self.dscp["M2"] = self.dscp.get("axis_neuron", self.dscp.get("M2", 4))
        self.dscp["ntype_max"] = 32
        self.dscp.setdefault("NI", self.max_nnei)
        self.dscp["NNODE_FEAS"] = [1, *list(neuron)]
        self.dscp["nlayer_fea"] = len(neuron)

        _sel_val = int(sel) if isinstance(sel, (int, float)) else int(sum(sel))
        if _sel_val <= 128:
            self.dscp["NSTEP"] = 0
        elif _sel_val <= 160:
            self.dscp["NSTEP"] = 8
        elif _sel_val <= 192:
            self.dscp["NSTEP"] = 16
        elif _sel_val <= 224:
            self.dscp["NSTEP"] = 24
        elif _sel_val <= 256:
            self.dscp["NSTEP"] = 32

        _nidp = self.dscp.get("NIDP", 256)
        self.dscp["NIX"] = 2 ** math.ceil(math.log2(_nidp / 1.5))

        self.ctrl["NSEL"] = NSTDM_VU13P
        self.ctrl["NSTDM"] = NSTDM_VU13P
        self.ctrl["NSTDM_M1"] = NSTDM_M1_VU13P
        self.ctrl["NSTDM_M2"] = 2
        self.ctrl["NSTDM_M1X"] = 8
        self.ctrl["MAX_NNEI"] = 256
        self.ctrl["NSADV"] = NSTDM_VU13P + 1
        if self.max_nnei >= 256:
            self.nbit["NBIT_NEIB"] = 9

        m1 = self.dscp.get("M1", 32)
        m2 = self.dscp.get("M2", 4)
        fit_neuron = self.fitn.get("neuron", [128, 128, 128])
        self.fitn["NNODE_FITS"] = [int(m1 * m2), *list(fit_neuron), 1]
        self.fitn["nlayer_fit"] = len(fit_neuron) + 1
        self.fitn["NLAYER"] = self.fitn["nlayer_fit"]
        if "NTAVC" not in self.fitn:
            tebd_dim = self.dscp.get("tebd_dim", 8)
            self.fitn["NTAVC"] = int(tebd_dim)

        _ntype_max = self.dscp.get("ntype_max", 32)
        _na_x = self.size.get("NaX", 32768) if self.size else 32768
        _nsel = self.ctrl.get("NSEL", NSTDM_VU13P)
        self.nbit["NBIT_SPE"] = max(math.ceil(math.log2(max(_ntype_max, 2))), 1)
        self.nbit["NBIT_LST"] = max(math.ceil(math.log2(max(_na_x, 2))), 1)
        self.nbit["NBIT_CRD3"] = self.nbit.get("NBIT_CRD", 32) * 3
        self.nbit["NBIT_ATOM"] = self.nbit["NBIT_SPE"] + self.nbit["NBIT_CRD3"]
        self.nbit["NBIT_ENE_FL"] = self.nbit.get("NBIT_FIT_DATA_FL", 23)
        self.nbit["NBIT_FLTM"] = 1 + self.nbit.get("NBIT_FLTF", 20)
        self.nbit["NBIT_FLTH"] = 1 + self.nbit["NBIT_FLTM"]
        self.nbit["NBIT_SEL"] = max(math.ceil(math.log2(max(_nsel, 2))), 1)
        neuron = self.dscp.get("neuron", [8, 16, 32])
        self.dscp["NNODE_FEAS"] = [1, *list(neuron)]
        self.dscp["nlayer_fea"] = len(neuron)

    def init_from_config(self, jdata: dict) -> None:
        self.config = jdata.copy()
        self.dscp = jdata.get("dscp", self.dscp)
        self.fitn = jdata.get("fitn", self.fitn)
        self.nbit = jdata.get("nbit", self.nbit)
        self.ctrl = jdata.get("ctrl", self.ctrl)
        self.size = jdata.get("size", self.size)
        self.version = 1
        self.dscp["ntypex"] = self.dscp.get("ntypex", self.dscp.get("ntype", 1))

    def init_config_by_version(self, version, max_nnei) -> None:
        self.version = 1
        self.ctrl["VERSION"] = 1
        self.max_nnei = int(max_nnei)
        nidp = self.dscp.get("NIDP", self.max_nnei)
        self.dscp["NIDP"] = nidp
        self.dscp["NIX"] = 2 ** math.ceil(math.log2(nidp / 1.5))

    def init_train_mode(self, mod="cnn") -> None:
        if mod == "cnn":
            self.restore_descriptor = False
            self.restore_fitting_net = False
            self.quantize_descriptor = False
            self.quantize_fitting_net = False
        elif mod == "qnn":
            self.restore_descriptor = True
            self.restore_fitting_net = True
            self.quantize_descriptor = True
            self.quantize_fitting_net = True

    def get_s_range(self, davg, dstd) -> None:
        from deepmd.pt.apumd.utils.op import r2s

        davg = np.array(davg, dtype=np.float64)
        dstd = np.array(dstd, dtype=np.float64)
        ntype = self.dscp.get("ntype", 1)
        rmin = self.dscp.get("rcut_smth", 0.5)
        rmax = self.dscp.get("rcut", 8.0)
        dmin = self.dscp.get("dmin", rmin)
        s0 = r2s(dmin, rmin, rmax)
        smin_ = -davg[:ntype, 0] / np.maximum(dstd[:ntype, 0], 1e-12)
        smax_ = (s0 - davg[:ntype, 0]) / np.maximum(dstd[:ntype, 0], 1e-12)
        self.dscp["smin"] = float(np.min(smin_))
        self.dscp["smax"] = float(np.max(smax_))

    def get_apumd_jdata(self) -> dict:
        return {
            "enable": self.enable,
            "version": 1,
            "device": "vu13p",
            "max_nnei": self.max_nnei,
            "net_size": self.net_size,
            "config_file": self.config_file,
            "weight_file": self.weight_file,
            "map_file": self.map_file,
            "restore_descriptor": self.restore_descriptor,
            "restore_fitting_net": self.restore_fitting_net,
            "quantize_descriptor": self.quantize_descriptor,
            "quantize_fitting_net": self.quantize_fitting_net,
        }

    def get_model_jdata(self) -> dict:
        descriptor = {
            "seed": 1,
            "sel": self.dscp.get("sel", self.dscp.get("SEL", 128)),
            "rcut": self.dscp.get("rcut", 6.0),
            "rcut_smth": self.dscp.get("rcut_smth", 0.5),
            "neuron": self.dscp.get("neuron", [8, 16, 32]),
            "axis_neuron": self.dscp.get("axis_neuron", self.dscp.get("M2", 4)),
            "type_one_side": self.dscp.get("type_one_side", True),
            "type": "se_atten",
            "tebd_input_mode": "strip",
            "smooth_type_embedding": True,
            "set_davg_zero": False,
            "use_tebd_bias": True,
            "attn": self.dscp.get("attn", self.net_size),
            "attn_layer": self.dscp.get("attn_layer", 0),
            "attn_dotr": self.dscp.get("attn_dotr", True),
            "attn_mask": self.dscp.get("attn_mask", False),
        }
        fit_neuron = self.fitn.get(
            "neuron", self.fitn.get("NNODE_FITS", [128, 128, 128, 1])[1:-1]
        )
        fitting_net = {"seed": 1, "neuron": list(fit_neuron), "resnet_dt": False}
        return {
            "descriptor": descriptor,
            "fitting_net": fitting_net,
            "type_map": [],
        }

    def disp_message(self) -> None:
        return None

    def save(self, save_path: str | None = None) -> None:
        if save_path is None:
            save_path = (
                self.config_file if getattr(self, "config_file", "") else self.save_path
            )
        else:
            self.save_path = save_path
        if not save_path:
            return
        _dir = os.path.dirname(save_path)
        if _dir:
            os.makedirs(_dir, exist_ok=True)
        self.ctrl["VERSION"] = 1
        self.ctrl["NSTDM"] = NSTDM_VU13P
        self.ctrl["NSTDM_M1"] = NSTDM_M1_VU13P
        self.ctrl["NSTDM_M2"] = 2
        self.ctrl["NSTDM_M1X"] = 8
        self.ctrl["MAX_NNEI"] = 256
        self.ctrl["NSEL"] = NSTDM_VU13P
        self.ctrl["NSADV"] = NSTDM_VU13P + 1
        if self.max_nnei >= 256:
            self.nbit["NBIT_NEIB"] = 9
        save_data = {
            "dscp": self.dscp,
            "fitn": self.fitn,
            "nbit": self.nbit,
            "ctrl": self.ctrl,
            "size": self.size,
        }
        np.save(save_path, [save_data])

    def get_dp_init_weights(self) -> dict:
        return self.weight


class ApumdConfig(_ApumdConfigBase):
    pass


apumd_cfg = ApumdConfig(jdata_deepmd_input["apumd"])
