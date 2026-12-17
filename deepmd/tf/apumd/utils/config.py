# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import logging
from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)

import numpy as np

from deepmd.tf.apumd.data.data import (
    APUMD_CITATION,
    APUMD_WELCOME,
    jdata_config_tmp,
    jdata_deepmd_input_tmp,
)
from deepmd.tf.apumd.utils.fio import (
    FioDic,
)
from deepmd.tf.apumd.utils.op import (
    r2s,
)
from deepmd.utils.argcheck_apumd import (
    validate_apumd_target_type_map,
)

log = logging.getLogger(__name__)


class ApumdConfig:
    r"""Configuration for APUMD
    record the message of model such as size, using apumd or not.

    Parameters
    ----------
    jdata
        a dictionary of input script

    References
    ----------
    DOI: 10.1038/s41524-022-00773-z
    """

    def __init__(self, jdata: dict):
        self.version = 0
        self.sub_version = 0
        self.enable = False
        self.map = {}
        self.config = copy.deepcopy(jdata_config_tmp)
        self.save_path = "apumd/config.npy"
        self.weight = {}
        self.init_from_jdata(jdata)

    @contextmanager
    def model_build(self) -> Iterator[None]:
        """Bind this trainer's configuration for the duration of graph construction."""
        token = _model_config.set(self)
        try:
            yield
        finally:
            _model_config.reset(token)

    def init_from_jdata(self, jdata: dict = {}):
        r"""Initialize this class with `jdata` loaded from input script."""
        if jdata == {}:
            return None
        self.apumd_jdata2verion(jdata)
        self.max_nnei = jdata["max_nnei"]
        self.fea_size = jdata["fea_size"]
        self.net_size = jdata["net_size"]
        self.map_file = jdata["map_file"]
        self.seed = jdata["seed"]
        self.config_file = jdata["config_file"]
        self.enable = jdata["enable"]
        self.weight_file = jdata["weight_file"]
        self.numb_fparam = jdata["numb_fparam"]
        self.restore_descriptor = jdata["restore_descriptor"]
        self.restore_fitting_net = jdata["restore_fitting_net"]
        self.quantize_descriptor = jdata["quantize_descriptor"]
        self.quantize_fitting_net = jdata["quantize_fitting_net"]
        # load data
        if self.enable:
            self.map = FioDic().load(self.map_file, {})
            self.weight = FioDic().load(self.weight_file, {})
            self.init_config_by_version(self.version, self.sub_version)
            load_config = FioDic().load(self.config_file, self.config)
            load_ctrl = load_config.get("ctrl") or {}
            if "VERSION" in load_ctrl:
                self.version = int(load_ctrl["VERSION"])
            if "SUB_VERSION" in load_ctrl:
                self.sub_version = int(load_ctrl["SUB_VERSION"])
            if "MAX_NNEI" in load_ctrl:
                self.max_nnei = int(load_ctrl["MAX_NNEI"])
            self.init_from_config(load_config)
            # if load the file, set net_size
            self.init_net_size()

    def apumd_jdata2verion(self, jdata):
        """
        Jdata is apumd item for input json file
        Version
            1.1.1.0 NI=128, M1=32, FittingNetNodes=128-128-128-1
            1.1.2.0 NI=256, M1=32, FittingNetNodes=128-128-128-1
            1.1.3.0 NI=128, M1=64, FittingNetNodes=256-256-256-1
            1.1.4.0 NI=256, M1=64, FittingNetNodes=256-256-256-1
            1.1.5.0 NI=128, M1=64, FittingNetNodes=128-128-128-1.
        """
        self.version = 0
        self.sub_version = 0

        if jdata["version"] == 1:
            self.version = 1
            if (
                jdata["max_nnei"] == 128
                and jdata["fea_size"] == 32
                and jdata["net_size"] == 128
            ):
                self.sub_version = 1
            if (
                jdata["max_nnei"] == 256
                and jdata["fea_size"] == 32
                and jdata["net_size"] == 128
            ):
                self.sub_version = 2
            if (
                jdata["max_nnei"] == 128
                and jdata["fea_size"] == 64
                and jdata["net_size"] == 256
            ):
                self.sub_version = 3
            if (
                jdata["max_nnei"] == 256
                and jdata["fea_size"] == 64
                and jdata["net_size"] == 256
            ):
                self.sub_version = 4
            if (
                jdata["max_nnei"] == 128
                and jdata["fea_size"] == 64
                and jdata["net_size"] == 128
            ):
                self.sub_version = 5
            if self.sub_version == 0:
                log.error(
                    "Unsupported model setting: "
                    f"max_nnei={jdata['max_nnei']}, "
                    f"fea_size={jdata['fea_size']}, "
                    f"net_size={jdata['net_size']}. "
                )

    def init_value(self):
        r"""Initialize member with dict."""
        self.dscp = self.config["dscp"]
        self.fitn = self.config["fitn"]
        self.dpin = self.config["dpin"]
        self.size = self.config["size"]
        self.ctrl = self.config["ctrl"]
        self.nbit = self.config["nbit"]

    def update_config(self):
        r"""Update config from dict."""
        self.config["dscp"] = self.dscp
        self.config["fitn"] = self.fitn
        self.config["dpin"] = self.dpin
        self.config["size"] = self.size
        self.config["ctrl"] = self.ctrl
        self.config["nbit"] = self.nbit

    def init_train_mode(self, mod="cnn"):
        r"""Configure for taining cnn or qnn."""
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

    def init_from_config(self, jdata):
        r"""Initialize member element one by one."""
        validate_apumd_target_type_map((jdata.get("dpin") or {}).get("type_map"))
        if "ctrl" in jdata.keys():
            self.init_config_by_version(
                jdata["ctrl"]["VERSION"], jdata["ctrl"]["SUB_VERSION"]
            )
        self.config = FioDic().update(jdata, self.config)
        self.config["dscp"] = self.init_dscp(self.config["dscp"], self.config)
        self.config["fitn"] = self.init_fitn(self.config["fitn"], self.config)
        self.config["dpin"] = self.init_dpin(self.config["dpin"], self.config)
        self.config["size"] = self.init_size(self.config["size"], self.config)
        self.config["ctrl"] = self.init_ctrl(self.config["ctrl"], self.config)
        self.config["nbit"] = self.init_nbit(self.config["nbit"], self.config)
        self.init_value()

    def init_config_by_version(self, version, sub_version):
        r"""Initialize version-dependent parameters."""
        self.version = version
        self.sub_version = sub_version
        version = f"{1}.{self.version}.{self.sub_version}.{0}"
        jdata_config, jdata_deepmd_input = self.set_jdata_by_version(version)
        self.jdata_deepmd_input = copy.deepcopy(jdata_deepmd_input)
        self.config = copy.deepcopy(jdata_config)

    def init_net_size(self):
        r"""Initialize net_size."""
        self.net_size = self.config["fitn"]["neuron"][0]
        if self.enable:
            self.config["fitn"]["neuron"] = [self.net_size] * 3

    def init_from_deepmd_input(self, jdata):
        r"""Initialize members with input script of deepmd."""
        validate_apumd_target_type_map(jdata.get("type_map"))
        fioObj = FioDic()
        self.config["dscp"] = fioObj.update(jdata["descriptor"], self.config["dscp"])
        self.config["fitn"] = fioObj.update(jdata["fitting_net"], self.config["fitn"])
        self.config["dscp"] = self.init_dscp(self.config["dscp"], self.config)
        self.config["fitn"] = self.init_fitn(self.config["fitn"], self.config)
        log.info(self.config["dscp"])
        dp_in = {"type_map": fioObj.get(jdata, "type_map", [])}
        self.config["dpin"] = fioObj.update(dp_in, self.config["dpin"])
        log.info(self.config["dscp"])
        self.init_net_size()
        self.init_value()
        log.info(self.config["dscp"])

    def init_dscp(self, jdata: dict, jdata_parent: dict = {}) -> dict:
        r"""Initialize members about descriptor."""
        jdata["M1"] = jdata["neuron"][-1]
        jdata["M2"] = jdata["axis_neuron"]
        # embedding
        jdata["SEL"] = jdata["sel"]
        if jdata["sel"] > self.max_nnei:
            log.error(
                f"The sel ({jdata['sel']}) cannot be greater than the max_nnei ({self.max_nnei})"
            )
            exit(1)
        jdata["NNODE_FEAS"] = [1] + jdata["neuron"]
        jdata["nlayer_fea"] = len(jdata["neuron"])
        jdata["same_net"] = 1 if jdata["type_one_side"] else 0
        # neighbor
        jdata["NI"] = jdata["sel"]
        jdata["NIDP"] = int(jdata["sel"])
        jdata["NIX"] = 2 ** int(np.ceil(np.log2(jdata["NIDP"] / 1.5)))
        # type
        jdata["ntype"] = jdata["ntype"]
        return jdata

    def init_fitn(self, jdata: dict, jdata_parent: dict = {}) -> dict:
        r"""Initialize members about fitting network."""
        M1 = jdata_parent["dscp"]["M1"]
        M2 = jdata_parent["dscp"]["M2"]

        jdata["NNODE_FITS"] = [int(M1 * M2)] + jdata["neuron"] + [1]
        jdata["nlayer_fit"] = len(jdata["neuron"]) + 1
        jdata["NLAYER"] = jdata["nlayer_fit"]
        jdata["numb_fparam"] = self.numb_fparam

        return jdata

    def init_dpin(self, jdata: dict, jdata_parent: dict = {}) -> dict:
        r"""Initialize members about other deepmd input."""
        return jdata

    def init_size(self, jdata: dict, jdata_parent: dict = {}) -> dict:
        r"""Initialize members about ram capacity."""
        jdata["NAEXT"] = jdata["Na"]
        jdata["NTYPE"] = jdata_parent["dscp"]["ntype_max"]
        return jdata

    def init_ctrl(self, jdata: dict, jdata_parent: dict = {}) -> dict:
        r"""Initialize members about control signal."""
        jdata["NSADV"] = jdata["NSTDM"] + 1
        jdata["NSEL"] = jdata["NSTDM"]
        return jdata

    def init_nbit(self, jdata: dict, jdata_parent: dict = {}) -> dict:
        r"""Initialize members about quantification precision."""
        Na = jdata_parent["size"]["Na"]
        NaX = jdata_parent["size"]["NaX"]
        ntype_max = jdata_parent["dscp"]["ntype_max"]
        NSEL = jdata_parent["ctrl"]["NSEL"]
        # general
        jdata["NBIT_FLTM"] = 1 + jdata["NBIT_FLTF"]
        jdata["NBIT_FLTH"] = 1 + jdata["NBIT_FLTM"]
        # atom
        jdata["NBIT_ENE_FL"] = jdata["NBIT_FIT_DATA_FL"]
        jdata["NBIT_SPE"] = int(np.ceil(np.log2(ntype_max)))
        jdata["NBIT_LST"] = int(np.ceil(np.log2(NaX)))
        jdata["NBIT_CRD3"] = jdata["NBIT_CRD"] * 3
        jdata["NBIT_ATOM"] = jdata["NBIT_SPE"] + jdata["NBIT_CRD3"]
        # middle result
        jdata["NBIT_SEL"] = int(np.ceil(np.log2(NSEL)))
        return jdata

    def save(self, file_name=None):
        r"""Save all configuration to file."""
        if file_name is None:
            file_name = self.save_path
        else:
            self.save_path = file_name
        self.update_config()
        FioDic().save(file_name, self.config)

    def set_ntype(self, ntype):
        r"""Set the number of type."""
        self.dscp["ntype"] = ntype
        self.config["dscp"]["ntype"] = ntype
        self.save()

    def get_s_range(self, davg, dstd):
        r"""Get the range of switch function."""
        rmin = self.dscp["rcut_smth"]
        rmax = self.dscp["rcut"]
        ntype = self.dscp["ntype"]
        dmin = self.dscp["dmin"]
        s0 = r2s(dmin, rmin, rmax)
        smin_ = -davg[:ntype, 0] / dstd[:ntype, 0]
        smax_ = (s0 - davg[:ntype, 0]) / dstd[:ntype, 0]
        smin = np.min(smin_)
        smax = np.max(smax_)
        self.dscp["smin"] = smin
        self.dscp["smax"] = smax
        self.save()
        # check
        log.info(f"the range of s is [{smin}, {smax}]")
        if smax - smin > 32.0:
            log.warning("the range of s is over the limit (smax - smin) > 32.0")
            log.warning(
                "Please reset the rcut_smth as a bigger value to fix this warning"
            )

    def get_dscp_jdata(self):
        r"""Generate `model/descriptor` in input script."""
        dscp = self.dscp
        jdata = self.jdata_deepmd_input["model"]["descriptor"]
        jdata["sel"] = self.max_nnei

        jdata["rcut"] = dscp["rcut"]
        jdata["rcut_smth"] = dscp["rcut_smth"]
        jdata["neuron"] = dscp["neuron"]
        jdata["seed"] = dscp["seed"]
        jdata["type_one_side"] = dscp["type_one_side"]
        jdata["axis_neuron"] = dscp["axis_neuron"]
        return jdata

    def get_fitn_jdata(self):
        r"""Generate `model/fitting_net` in input script."""
        fitn = self.fitn
        jdata = self.jdata_deepmd_input["model"]["fitting_net"]
        jdata["neuron"] = fitn["neuron"]
        jdata["seed"] = fitn["seed"]
        jdata["numb_fparam"] = fitn["numb_fparam"]
        return jdata

    def get_model_jdata(self):
        r"""Generate `model` in input script."""
        jdata = self.jdata_deepmd_input["model"]
        log.info(jdata)
        jdata["descriptor"] = self.get_dscp_jdata()
        jdata["fitting_net"] = self.get_fitn_jdata()
        log.info(jdata)
        if len(self.dpin["type_map"]) > 0:
            jdata["type_map"] = self.dpin["type_map"]
        return jdata

    def get_apumd_jdata(self):
        r"""Generate `apumd` in input script."""
        jdata = self.jdata_deepmd_input["apumd"]
        jdata["version"] = self.version
        jdata["max_nnei"] = self.max_nnei
        jdata["fea_size"] = self.fea_size
        jdata["net_size"] = self.net_size
        jdata["seed"] = self.seed
        jdata["config_file"] = self.config_file
        jdata["weight_file"] = self.weight_file
        jdata["map_file"] = self.map_file
        jdata["numb_fparam"] = self.numb_fparam
        jdata["enable"] = self.enable
        jdata["restore_descriptor"] = self.restore_descriptor
        jdata["restore_fitting_net"] = self.restore_fitting_net
        jdata["quantize_descriptor"] = self.quantize_descriptor
        jdata["quantize_fitting_net"] = self.quantize_fitting_net
        return jdata

    def get_learning_rate_jdata(self):
        r"""Generate `learning_rate` in input script."""
        return self.jdata_deepmd_input["learning_rate"]

    def get_loss_jdata(self):
        r"""Generate `loss` in input script."""
        return self.jdata_deepmd_input["loss"]

    def get_training_jdata(self):
        r"""Generate `training` in input script."""
        return self.jdata_deepmd_input["training"]

    def get_deepmd_jdata(self):
        r"""Generate input script with member element one by one."""
        jdata = copy.deepcopy(self.jdata_deepmd_input)
        jdata["model"] = self.get_model_jdata()
        jdata["apumd"] = self.get_apumd_jdata()
        jdata["learning_rate"] = self.get_learning_rate_jdata()
        jdata["loss"] = self.get_loss_jdata()
        jdata["training"] = self.get_training_jdata()
        return jdata

    def get_dp_init_weights(self):
        r"""Build the weight dict for initialization of net."""
        dic = {}
        for key in self.weight.keys():
            key2 = key.replace(".", "/")
            dic[key2] = self.weight[key]
        return dic

    def disp_message(self):
        r"""Display the log of APUMD."""
        APUMD_CONFIG = (
            f"enable: {self.enable}",
            f"net_size: {self.net_size}",
            f"fea_size: {self.fea_size}",
            f"map_file: {self.map_file}",
            f"config_file: {self.config_file}",
            f"weight_file: {self.weight_file}",
            f"restore_descriptor: {self.restore_descriptor}",
            f"restore_fitting_net: {self.restore_fitting_net}",
            f"quantize_descriptor: {self.quantize_descriptor}",
            f"quantize_fitting_net: {self.quantize_fitting_net}",
        )
        for message in APUMD_WELCOME + APUMD_CITATION + APUMD_CONFIG:
            log.info(message)

    def set_jdata_by_version(self, version):
        """
        Version
        NI 相邻数
        M1 featureNet的输出维度
        FIT_NODE fitingNet隐藏层节点数大小.

        1.1.1.0 NI=128, M1=32, FIT_NODE=128
        1.1.2.0 NI=256, M1=32, FIT_NODE=128
        1.1.3.0 NI=128, M1=64, FIT_NODE=256
        1.1.4.0 NI=256, M1=64, FIT_NODE=256
        1.1.5.0 NI=256, M1=64, FIT_NODE=128
        FittingNetNodes=FIT_NODE-FIT_NODE-FIT_NODE-1
        """
        jdata = copy.deepcopy(jdata_config_tmp)
        if version not in "1.1.1.0,1.1.2.0,1.1.3.0,1.1.4.0,1.1.5.0".split(","):
            log.error("Your setting is invaild!")
            exit()
            return jdata
        # modify according to version
        fioObj = FioDic()
        DEVICE, VERSION, SUB_VERSION, PATCH_VERSION = [
            int(v) for v in version.split(".")
        ]
        if version == "1.1.1.0":
            M1 = 32
            FIT_NODE = 128
            MAX_NNEI = 128
            NSTDM = 32
            NSTDM_M1 = M1
        if version == "1.1.2.0":
            M1 = 32
            FIT_NODE = 128
            MAX_NNEI = 256
            NSTDM = 64
            NSTDM_M1 = M1
        if version == "1.1.3.0":
            M1 = 64
            FIT_NODE = 256
            MAX_NNEI = 128
            NSTDM = 64
            NSTDM_M1 = M1
        if version == "1.1.4.0":
            M1 = 64
            FIT_NODE = 256
            MAX_NNEI = 256
            NSTDM = 128
            NSTDM_M1 = M1
        if version == "1.1.5.0":
            M1 = 64
            FIT_NODE = 128
            MAX_NNEI = 128
            NSTDM = 64
            NSTDM_M1 = M1
        jdata["dscp"]["sel"] = MAX_NNEI
        jdata["dscp"]["NI"] = MAX_NNEI
        # jdata['dscp']['neuron'] = [M1//4, M1//2, M1]
        jdata["dscp"]["neuron"] = [M1, M1, M1]
        jdata["fitn"]["neuron"] = [FIT_NODE, FIT_NODE, FIT_NODE]
        jdata["ctrl"]["VERSION"] = VERSION
        jdata["ctrl"]["SUB_VERSION"] = SUB_VERSION
        jdata["ctrl"]["PATCH_VERSION"] = PATCH_VERSION
        jdata["ctrl"]["MAX_NNEI"] = MAX_NNEI
        jdata["ctrl"]["NSTDM"] = NSTDM
        jdata["ctrl"]["NSTDM_M1"] = NSTDM_M1
        jdata["ctrl"]["NSTDM_M2"] = NSTDM // NSTDM_M1
        jdata1 = jdata
        jdata = copy.deepcopy(jdata_deepmd_input_tmp)
        # jdata['model']['descriptor']['neuron'] = [M1//4, M1//2, M1]
        jdata["model"]["descriptor"]["neuron"] = [M1, M1, M1]
        jdata["model"]["fitting_net"]["neuron"] = [FIT_NODE, FIT_NODE, FIT_NODE]
        jdata["apumd"]["version"] = VERSION
        jdata["apumd"]["max_nnei"] = MAX_NNEI
        jdata["apumd"]["fea_size"] = M1
        jdata["apumd"]["net_size"] = FIT_NODE

        jdata["model"]["descriptor"]["seed"] = int(self.seed[0] + 0)
        jdata["model"]["fitting_net"]["seed"] = int(self.seed[1] + 0)
        jdata2 = jdata
        return jdata1, jdata2


# Model construction must not inherit the settings used to pack a device file.
_model_config: ContextVar[ApumdConfig] = ContextVar(
    "tf_apumd_model_config", default=ApumdConfig({})
)


def get_model_config() -> ApumdConfig:
    """Return the current trainer's settings or the disabled model default."""
    return _model_config.get()


# The standalone normalization, map and wrap commands share this export state.
apumd_cfg = ApumdConfig(jdata_deepmd_input_tmp["apumd"])


def get_device_config() -> ApumdConfig:
    """Use the trainer's settings for a graph or the explicit APUMD command's settings."""
    return _model_config.get(apumd_cfg)
