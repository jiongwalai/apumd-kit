# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD configuration for the PyTorch backend.

1:1 port of ``deepmd/tf/apumd/utils/config.py``: same fields, same version
table (``1.1.1.0`` ... ``1.1.5.0``) and same ``init_*`` / ``get_*`` helpers, so
that ``config.npy`` written by PT is field-by-field identical to TF.

Intentional deviations from TF (all of them documented inline):

* invalid settings raise ``ValueError`` instead of calling ``exit()``;
* ``init_config_by_version`` also refreshes ``max_nnei`` / ``fea_size`` from
  the version table (TF keeps whatever ``jdata`` carried, which makes the
  standalone ``mapt`` step reject ``sel=256`` configs);
* ``set_ntype`` / ``get_s_range`` work on ``self`` instead of the module level
  ``apumd_cfg`` singleton and never save by themselves (the caller saves);
* the PT-only ``device`` attribute (default ``vu13p``), the ``.npy`` loading
  retry used when several ranks read a file that is still being flushed, and
  ``apply_min_nbor_dist``, which carries TF's ``check_switch_range`` dmin
  priority.
"""

from __future__ import annotations

import copy
import logging
import os
import time
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.pt.apumd.data.data import (
    APUMD_CITATION,
    APUMD_WELCOME,
    jdata_config_tmp,
    jdata_deepmd_input_tmp,
)
from deepmd.pt.apumd.utils.fio import (
    FioDic,
)
from deepmd.pt.apumd.utils.op import (
    r2s,
)
from deepmd.utils.argcheck_apumd import (
    validate_apumd_target_type_map,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

log = logging.getLogger(__name__)

#: Minimum neighbor distance below which the value stored in ``weight.npy`` is
#: considered unusable (TF ``check_switch_range``).
DMIN_EPSILON = 1e-6
MIN_NBOR_DIST_KEY = "train_attr.min_nbor_dist"
#: PT-only: default target hardware package of the APUMD device model.
DEFAULT_DEVICE = "vu13p"

_LOAD_RETRIES = 30
_LOAD_DELAY = 2.0

# Defaults used when a (partial) jdata block omits a field.
_APUMD_JDATA_DEFAULT = copy.deepcopy(jdata_deepmd_input_tmp["apumd"])

#: version -> (fea_size/M1, net_size/FIT_NODE, MAX_NNEI, NSTDM)
_VERSION_PARAMS = {
    "1.1.1.0": (32, 128, 128, 32),
    "1.1.2.0": (32, 128, 256, 64),
    "1.1.3.0": (64, 256, 128, 64),
    "1.1.4.0": (64, 256, 256, 128),
    "1.1.5.0": (64, 128, 128, 64),
}

#: (max_nnei, fea_size, net_size) -> sub_version
_SUB_VERSION_TABLE = {
    (128, 32, 128): 1,
    (256, 32, 128): 2,
    (128, 64, 256): 3,
    (256, 64, 256): 4,
    (128, 64, 128): 5,
}


def _as_scalar(value) -> float | None:
    """Return ``value`` as a python float (``None`` stays ``None``)."""
    if value is None:
        return None
    return float(np.asarray(value, dtype=np.float64).reshape(-1)[0])


def _load_dict(file_name: str, default_value: dict) -> dict:
    """Load a ``.npy`` (or ``.json``) dictionary, retrying while being written."""
    if not file_name or not os.path.isfile(file_name):
        # Missing file: keep TF behaviour (warn + default).
        return FioDic().load(file_name, default_value)
    for attempt in range(_LOAD_RETRIES):
        try:
            return FioDic().load(file_name, default_value)
        except (EOFError, ValueError, OSError):
            if attempt == _LOAD_RETRIES - 1:
                raise
            time.sleep(_LOAD_DELAY)
    return default_value


class ApumdConfig:
    r"""Configuration for APUMD.

    Records the message of the model such as size, and whether APUMD is used.

    Parameters
    ----------
    jdata
        the ``apumd`` block of the input script

    References
    ----------
    DOI: 10.1038/s41524-022-00773-z
    """

    def __init__(self, jdata: dict) -> None:
        self.version = 0
        self.sub_version = 0
        self.enable = False
        self.map = {}
        self.config = copy.deepcopy(jdata_config_tmp)
        self.save_path = "apumd/config.npy"
        self.weight = {}
        # PT-only attribute: never written into config.npy
        self.device = DEFAULT_DEVICE
        self.jdata_deepmd_input = copy.deepcopy(jdata_deepmd_input_tmp)
        # Defaults so that a partial/empty jdata never leaves members unset.
        default = _APUMD_JDATA_DEFAULT
        self.max_nnei = default["max_nnei"]
        self.fea_size = default["fea_size"]
        self.net_size = default["net_size"]
        self.seed = list(default["seed"])
        self.numb_fparam = default["numb_fparam"]
        self.map_file = default["map_file"]
        self.config_file = default["config_file"]
        self.weight_file = default["weight_file"]
        self.restore_descriptor = default["restore_descriptor"]
        self.restore_fitting_net = default["restore_fitting_net"]
        self.quantize_descriptor = default["quantize_descriptor"]
        self.quantize_fitting_net = default["quantize_fitting_net"]
        self.init_value()
        self.init_from_jdata(jdata)

    @contextmanager
    def model_build(self) -> Iterator[None]:
        """Expose training settings only while constructing the APUMD model."""
        token = _model_config.set(self if self.enable else None)
        try:
            yield
        finally:
            _model_config.reset(token)

    @property
    def building_model(self) -> bool:
        """Whether this build explicitly opted in to the runtime configuration."""
        return _model_config.get() is self

    def init_from_jdata(self, jdata: dict = {}) -> None:
        r"""Initialize this class with `jdata` loaded from input script."""
        if jdata == {}:
            return None
        self.apumd_jdata2verion(jdata)
        default = _APUMD_JDATA_DEFAULT
        self.max_nnei = int(jdata.get("max_nnei", default["max_nnei"]))
        self.fea_size = int(jdata.get("fea_size", default["fea_size"]))
        self.net_size = int(jdata.get("net_size", default["net_size"]))
        self.map_file = jdata.get("map_file", default["map_file"])
        self.seed = [int(v) for v in jdata.get("seed", default["seed"])]
        self.config_file = jdata.get("config_file", default["config_file"])
        self.enable = bool(jdata.get("enable", default["enable"]))
        self.weight_file = jdata.get("weight_file", default["weight_file"])
        self.numb_fparam = int(jdata.get("numb_fparam", default["numb_fparam"]))
        self.restore_descriptor = bool(
            jdata.get("restore_descriptor", default["restore_descriptor"])
        )
        self.restore_fitting_net = bool(
            jdata.get("restore_fitting_net", default["restore_fitting_net"])
        )
        self.quantize_descriptor = bool(
            jdata.get("quantize_descriptor", default["quantize_descriptor"])
        )
        self.quantize_fitting_net = bool(
            jdata.get("quantize_fitting_net", default["quantize_fitting_net"])
        )
        # PT-only: target device package of the quantized model
        self.device = jdata.get("device", DEFAULT_DEVICE)
        # load data
        if self.enable:
            self.map = _load_dict(self.map_file, {})
            self.weight = _load_dict(self.weight_file, {})
            self.init_config_by_version(self.version, self.sub_version)
            load_config = _load_dict(self.config_file, self.config)
            self.init_from_config(load_config)
            # if load the file, set net_size
            self.init_net_size()

    def apumd_jdata2verion(self, jdata) -> None:
        r"""Derive ``version`` / ``sub_version`` from the ``apumd`` block.

        ``jdata`` is the apumd item of the input script.  Version
            1.1.1.0 NI=128, M1=32, FittingNetNodes=128-128-128-1
            1.1.2.0 NI=256, M1=32, FittingNetNodes=128-128-128-1
            1.1.3.0 NI=128, M1=64, FittingNetNodes=256-256-256-1
            1.1.4.0 NI=256, M1=64, FittingNetNodes=256-256-256-1
            1.1.5.0 NI=128, M1=64, FittingNetNodes=128-128-128-1
        """
        self.version = 0
        self.sub_version = 0
        default = _APUMD_JDATA_DEFAULT
        if int(jdata.get("version", default["version"])) != 1:
            return None
        self.version = 1
        comb = (
            int(jdata.get("max_nnei", default["max_nnei"])),
            int(jdata.get("fea_size", default["fea_size"])),
            int(jdata.get("net_size", default["net_size"])),
        )
        self.sub_version = _SUB_VERSION_TABLE.get(comb, 0)
        if self.sub_version == 0:
            log.error(
                "Unsupported model setting: "
                "max_nnei=%d, fea_size=%d, net_size=%d. Allowed combinations are %s.",
                comb[0],
                comb[1],
                comb[2],
                sorted(_SUB_VERSION_TABLE),
            )
            raise ValueError(
                f"Unsupported APUMD model setting: max_nnei={comb[0]}, "
                f"fea_size={comb[1]}, net_size={comb[2]}; allowed combinations: "
                f"{sorted(_SUB_VERSION_TABLE)}"
            )
        return None

    def init_value(self) -> None:
        r"""Initialize member with dict."""
        self.dscp = self.config["dscp"]
        self.fitn = self.config["fitn"]
        self.dpin = self.config["dpin"]
        self.size = self.config["size"]
        self.ctrl = self.config["ctrl"]
        self.nbit = self.config["nbit"]

    def update_config(self) -> None:
        r"""Update config from dict."""
        self.config["dscp"] = self.dscp
        self.config["fitn"] = self.fitn
        self.config["dpin"] = self.dpin
        self.config["size"] = self.size
        self.config["ctrl"] = self.ctrl
        self.config["nbit"] = self.nbit

    def init_train_mode(self, mod="cnn") -> None:
        r"""Configure for training cnn or qnn."""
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

    def init_from_config(self, jdata) -> None:
        r"""Initialize member element one by one."""
        validate_apumd_target_type_map((jdata.get("dpin") or {}).get("type_map"))
        if "ctrl" in jdata:
            ctrl = jdata["ctrl"]
            self.init_config_by_version(
                ctrl.get("VERSION", self.version),
                ctrl.get("SUB_VERSION", self.sub_version),
            )
        self.config = FioDic().update(jdata, self.config)
        self.config["dscp"] = self.init_dscp(self.config["dscp"], self.config)
        self.config["fitn"] = self.init_fitn(self.config["fitn"], self.config)
        self.config["dpin"] = self.init_dpin(self.config["dpin"], self.config)
        self.config["size"] = self.init_size(self.config["size"], self.config)
        self.config["ctrl"] = self.init_ctrl(self.config["ctrl"], self.config)
        self.config["nbit"] = self.init_nbit(self.config["nbit"], self.config)
        self.init_value()

    def init_config_by_version(self, version, sub_version) -> None:
        r"""Initialize version-dependent parameters."""
        self.version = version
        self.sub_version = sub_version
        version = f"{1}.{self.version}.{self.sub_version}.{0}"
        jdata_config, jdata_deepmd_input = self.set_jdata_by_version(version)
        self.jdata_deepmd_input = copy.deepcopy(jdata_deepmd_input)
        self.config = copy.deepcopy(jdata_config)
        # PT: keep the scalar attributes consistent with the version table. TF
        # leaves them at the value carried by jdata, which forces every caller
        # of init_dscp() after loading a config to pass the matching max_nnei.
        self.max_nnei = int(self.config["ctrl"]["MAX_NNEI"])
        self.fea_size = int(self.jdata_deepmd_input["apumd"]["fea_size"])
        self.init_value()

    def init_net_size(self) -> None:
        r"""Initialize net_size."""
        self.net_size = self.config["fitn"]["neuron"][0]
        if self.enable:
            self.config["fitn"]["neuron"] = [self.net_size] * 3

    def init_from_deepmd_input(self, jdata: dict) -> None:
        r"""Initialize members with input script of deepmd."""
        validate_apumd_target_type_map(jdata.get("type_map"))
        fioObj = FioDic()
        self.config["dscp"] = fioObj.update(
            jdata.get("descriptor", {}), self.config["dscp"]
        )
        self.config["fitn"] = fioObj.update(
            jdata.get("fitting_net", {}), self.config["fitn"]
        )
        self.config["dscp"] = self.init_dscp(self.config["dscp"], self.config)
        self.config["fitn"] = self.init_fitn(self.config["fitn"], self.config)
        log.info(self.config["dscp"])
        dp_in = {"type_map": fioObj.get(jdata, "type_map", [])}
        self.config["dpin"] = fioObj.update(dp_in, self.config["dpin"])
        self.init_net_size()
        self.init_value()
        log.info(self.config["dscp"])

    def init_dscp(self, jdata: dict, jdata_parent: dict | None = None) -> dict:
        r"""Initialize members about descriptor."""
        jdata["M1"] = jdata["neuron"][-1]
        jdata["M2"] = jdata["axis_neuron"]
        # embedding
        sel = jdata["sel"]
        if isinstance(sel, list | tuple | np.ndarray):
            sel = int(np.max(sel))
        jdata["SEL"] = sel
        if int(sel) > int(self.max_nnei):
            log.error(
                "The sel (%s) cannot be greater than the max_nnei (%s)",
                sel,
                self.max_nnei,
            )
            raise ValueError(
                f"The APUMD descriptor sel ({sel}) cannot be greater than the "
                f"apumd.max_nnei ({self.max_nnei}); set apumd.max_nnei>={sel} "
                "in the input script"
            )
        jdata["NNODE_FEAS"] = [1, *list(jdata["neuron"])]
        jdata["nlayer_fea"] = len(jdata["neuron"])
        jdata["same_net"] = 1 if jdata["type_one_side"] else 0
        # neighbor
        jdata["NI"] = sel
        jdata["NIDP"] = int(sel)
        jdata["NIX"] = 2 ** int(np.ceil(np.log2(jdata["NIDP"] / 1.5)))
        # type
        jdata["ntype"] = jdata["ntype"]
        return jdata

    def init_fitn(self, jdata: dict, jdata_parent: dict | None = None) -> dict:
        r"""Initialize members about fitting network."""
        jdata_parent = jdata_parent if jdata_parent is not None else self.config
        M1 = jdata_parent["dscp"]["M1"]
        M2 = jdata_parent["dscp"]["M2"]

        jdata["NNODE_FITS"] = [int(M1 * M2), *list(jdata["neuron"]), 1]
        jdata["nlayer_fit"] = len(jdata["neuron"]) + 1
        jdata["NLAYER"] = jdata["nlayer_fit"]
        jdata["numb_fparam"] = self.numb_fparam

        return jdata

    def init_dpin(self, jdata: dict, jdata_parent: dict | None = None) -> dict:
        r"""Initialize members about other deepmd input."""
        return jdata

    def init_size(self, jdata: dict, jdata_parent: dict | None = None) -> dict:
        r"""Initialize members about ram capacity."""
        jdata_parent = jdata_parent if jdata_parent is not None else self.config
        jdata["NAEXT"] = jdata["Na"]
        jdata["NTYPE"] = jdata_parent["dscp"]["ntype_max"]
        return jdata

    def init_ctrl(self, jdata: dict, jdata_parent: dict | None = None) -> dict:
        r"""Initialize members about control signal."""
        jdata["NSADV"] = jdata["NSTDM"] + 1
        jdata["NSEL"] = jdata["NSTDM"]
        return jdata

    def init_nbit(self, jdata: dict, jdata_parent: dict | None = None) -> dict:
        r"""Initialize members about quantification precision."""
        jdata_parent = jdata_parent if jdata_parent is not None else self.config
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

    def save(self, file_name: str | None = None) -> None:
        r"""Save all configuration to file."""
        if file_name is None:
            file_name = self.save_path
        else:
            self.save_path = file_name
        self.update_config()
        FioDic().save(file_name, self.config)

    def set_ntype(self, ntype) -> None:
        r"""Set the number of types (caller saves the config)."""
        self.dscp["ntype"] = ntype
        self.config["dscp"]["ntype"] = ntype

    def get_s_range(self, davg, dstd) -> None:
        r"""Get the range of the switch function from ``dscp['dmin']``."""
        if davg is None or dstd is None:
            return None
        rmin = self.dscp["rcut_smth"]
        rmax = self.dscp["rcut"]
        ntype = self.dscp["ntype"]
        if ntype is None:
            return None
        ntype = int(ntype)
        if ntype <= 0:
            return None
        dmin = self.dscp["dmin"]
        s0 = r2s(dmin, rmin, rmax)
        if s0 <= 0.0 and dmin > 0.0:
            # r2s returns 0 for r <= 0.01 or r > rmax: a positive shortest
            # neighbor distance that still maps to s == 0 sits outside the
            # switch-function domain, so the s range collapses and the s->G
            # table cannot cover the data at all. dmin == 0 is the untouched
            # template default: the range collapses by design and is rejected
            # later if it stays unset.
            raise ValueError(
                f"the shortest neighbor distance dmin={dmin:.4f} A is outside the "
                f"switch-function domain ({rmin:.4f}, {rmax:.4f}] A (rcut_smth, "
                "rcut): s(dmin)=0 and the s range would collapse. Increase "
                "apumd.rcut, or regenerate the statistics for a denser dataset."
            )
        davg = np.asarray(davg, dtype=np.float64)
        dstd = np.asarray(dstd, dtype=np.float64)
        smin_ = -davg[:ntype, 0] / dstd[:ntype, 0]
        smax_ = (s0 - davg[:ntype, 0]) / dstd[:ntype, 0]
        smin = float(np.min(smin_))
        smax = float(np.max(smax_))
        self.dscp["smin"] = smin
        self.dscp["smax"] = smax
        # check
        log.info("the range of s is [%s, %s]", smin, smax)
        if smax - smin > 32.0:
            # The s->G LUT only covers [smin, smin+32]; neighbors with a
            # normalized s beyond that index outside the table.  Quantify the
            # offending distance for the worst type so the message names the
            # failure.
            worst_t = int(np.argmax(smax_))
            s_raw_edge = (smin + 32.0) * dstd[worst_t, 0] + davg[worst_t, 0]
            r_edge = (
                float(1.0 / s_raw_edge)
                if s_raw_edge > 0 and rmin >= s_raw_edge
                else None
            )
            geo = (
                f"neighbor distances below {r_edge:.4f} A index outside the s->G table"
                if r_edge is not None
                else "the table does not cover the full s range"
            )
            log.warning("the range of s is over the limit (smax - smin) > 32.0")
            log.warning("%s", geo)
            log.warning(
                "Please reset the rcut_smth as a bigger value to fix this warning"
            )
        return None

    def apply_min_nbor_dist(self, weight: dict | None = None, graph_value=None):
        r"""Set ``dscp['dmin']`` with the priority used by TF.

        TF ``deepmd/tf/apumd/descriptor/se_atten.py:check_switch_range``:

        1. use the ``train_attr/min_nbor_dist`` value of the graph
           (``graph_value``) when it is available;
        2. otherwise use ``weight["train_attr.min_nbor_dist"]``; a value below
           ``1e-6`` falls back to ``dscp["rcut_smth"]``;
        3. when neither is available, ``dscp["dmin"]`` is left untouched.

        The caller is responsible for the following ``get_s_range()`` /
        ``save()`` calls.

        Returns
        -------
        float or None
            the value written into ``dscp['dmin']``, ``None`` when untouched.
        """
        if weight is None:
            weight = self.weight
        min_dist = None
        if graph_value is not None:
            min_dist = _as_scalar(graph_value)
        elif weight is not None and MIN_NBOR_DIST_KEY in weight:
            min_dist = _as_scalar(weight[MIN_NBOR_DIST_KEY])
            if min_dist is None or min_dist < DMIN_EPSILON:
                min_dist = float(self.dscp["rcut_smth"])
        if min_dist is not None:
            self.dscp["dmin"] = min_dist
        return min_dist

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
        jdata["descriptor"] = self.get_dscp_jdata()
        jdata["fitting_net"] = self.get_fitn_jdata()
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

    def get_dp_init_weights(self) -> dict:
        r"""Build the weight dict for initialization of net.

        TF converts ``"."`` into ``"/"`` for ``tf.constant_initializer``; the PT
        consumers index the dict with the original dotted keys, so the dict is
        returned unchanged.
        """
        return dict(self.weight)

    def disp_message(self) -> None:
        r"""Display the log of APUMD."""
        apumd_config = (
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
        for message in APUMD_WELCOME + APUMD_CITATION + apumd_config:
            log.info(message)

    def set_jdata_by_version(self, version):
        r"""Return the config/deepmd-input templates of one APUMD version.

        Version
        NI 相邻数
        M1 featureNet的输出维度
        FIT_NODE fitingNet隐藏层节点数大小

        1.1.1.0 NI=128, M1=32, FIT_NODE=128
        1.1.2.0 NI=256, M1=32, FIT_NODE=128
        1.1.3.0 NI=128, M1=64, FIT_NODE=256
        1.1.4.0 NI=256, M1=64, FIT_NODE=256
        1.1.5.0 NI=128, M1=64, FIT_NODE=128
        FittingNetNodes=FIT_NODE-FIT_NODE-FIT_NODE-1
        """
        params = _VERSION_PARAMS.get(version)
        if params is None:
            log.error("Your setting is invaild!")
            raise ValueError(
                f"Your setting is invaild! Unsupported APUMD version: {version}; "
                f"supported versions: {sorted(_VERSION_PARAMS)}"
            )
        M1, FIT_NODE, MAX_NNEI, NSTDM = params
        _, VERSION, SUB_VERSION, PATCH_VERSION = [int(v) for v in version.split(".")]
        # hardware configuration
        jdata = copy.deepcopy(jdata_config_tmp)
        jdata["dscp"]["sel"] = MAX_NNEI
        jdata["dscp"]["NI"] = MAX_NNEI
        jdata["dscp"]["neuron"] = [M1, M1, M1]
        jdata["fitn"]["neuron"] = [FIT_NODE, FIT_NODE, FIT_NODE]
        jdata["ctrl"]["VERSION"] = VERSION
        jdata["ctrl"]["SUB_VERSION"] = SUB_VERSION
        jdata["ctrl"]["PATCH_VERSION"] = PATCH_VERSION
        jdata["ctrl"]["MAX_NNEI"] = MAX_NNEI
        jdata["ctrl"]["NSTDM"] = NSTDM
        jdata["ctrl"]["NSTDM_M1"] = M1
        jdata["ctrl"]["NSTDM_M2"] = NSTDM // M1
        jdata1 = jdata
        # input script of deepmd
        jdata = copy.deepcopy(jdata_deepmd_input_tmp)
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


# Mapping, packing and training share this configuration. Only an explicit
# training build may use it to override model parameters. Inference and
# conversion rebuild from the checkpoint, including its own APUMD flags.
_model_config: ContextVar[ApumdConfig | None] = ContextVar(
    "apumd_model_config", default=None
)
apumd_cfg = ApumdConfig(jdata_deepmd_input_tmp["apumd"])
