# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import logging
import os
from pathlib import Path
from typing import (
    Any,
)

from deepmd.tf.apumd.data.data import (
    jdata_deepmd_input_tmp,
)
from deepmd.tf.apumd.entrypoints.mapt import (
    mapt,
)
from deepmd.tf.apumd.entrypoints.wrap import (
    wrap,
)
from deepmd.tf.entrypoints.freeze import (
    freeze,
)
from deepmd.tf.entrypoints.train import (
    train,
)
from deepmd.tf.env import (
    tf,
)
from deepmd.utils.argcheck_apumd import (
    ZBL_MODEL_KEYS,
    validate_apumd_target_type_map,
)

from deepmd.tf.apumd.utils.config import (
    ApumdConfig,
    apumd_cfg,
)
from deepmd.tf.apumd.utils.fio import (
    FioDic,
)

log = logging.getLogger(__name__)

jdata_cmd_train = {
    "INPUT": "train.json",
    "init_model": None,
    "restart": None,
    "output": "out.json",
    "init_frz_model": None,
    "mpi_log": "master",
    "log_level": 2,
    "log_path": "train.log",
    "is_compress": False,
}

jdata_cmd_freeze = {
    "checkpoint_folder": ".",
    "output": "frozen_model.pb",
    "node_names": None,
    "apumd_weight": "apumd/weight.npy",
}


def normalized_input(fn: str, PATH_CNN: str, CONFIG_CNN: str) -> dict:
    r"""Normalize a input script file for continuous neural network."""
    f = FioDic()
    jdata = f.load(fn, copy.deepcopy(jdata_deepmd_input_tmp))
    derive_apumd_model(jdata, fn, CONFIG_CNN, apumd_cfg)
    # training
    jdata_train = f.get(jdata, "training", {})
    jdata_train["disp_training"] = True
    jdata_train["time_training"] = True
    jdata_train["profiling"] = False
    jdata_train["disp_file"] = os.path.join(
        PATH_CNN, os.path.basename(jdata_train.get("disp_file", "lcurve.out"))
    )
    jdata_train["save_ckpt"] = os.path.join(
        PATH_CNN, os.path.basename(jdata_train.get("save_ckpt", "model.ckpt"))
    )
    return jdata


def derive_apumd_model(
    jdata: dict, fn: str, config_file: str, config: ApumdConfig
) -> None:
    """Expand the APUMD model in place without changing training paths."""
    f = FioDic()
    # apumd
    jdata_apumd = copy.deepcopy(jdata_deepmd_input_tmp["apumd"])
    jdata_apumd["enable"] = True
    jdata_apumd["config_file"] = config_file
    jdata_apumd_ = f.get(jdata, "apumd", jdata_apumd)
    jdata_apumd = f.update(jdata_apumd_, jdata_apumd)
    jdata_apumd["enable"] = True
    effective_apumd = dict(jdata_apumd)
    effective_apumd.update(jdata_apumd_)
    user_model = dict(jdata.get("model") or {})
    user_descriptor = dict(user_model.get("descriptor") or {})
    user_fitting = dict(user_model.get("fitting_net") or {})
    model_sel = user_descriptor.get("sel")
    if "max_nnei" not in effective_apumd and model_sel is not None:
        effective_apumd["max_nnei"] = (
            sum(model_sel) if isinstance(model_sel, list) else model_sel
        )
    for key in ("rcut", "rcut_smth"):
        if key not in effective_apumd and key in user_descriptor:
            effective_apumd[key] = user_descriptor[key]
    # model
    jdata_model = {
        "descriptor": {
            "seed": effective_apumd.get(
                "seed", [user_descriptor.get("seed", 1), user_fitting.get("seed", 1)]
            )[0],
            "sel": effective_apumd["max_nnei"],
            "rcut": effective_apumd["rcut"],
            "rcut_smth": effective_apumd["rcut_smth"],
        },
        "fitting_net": {
            "seed": effective_apumd.get(
                "seed", [user_descriptor.get("seed", 1), user_fitting.get("seed", 1)]
            )[1]
        },
        "type_map": [],
    }
    apumd_type_map = effective_apumd.get("type_map", [])
    model_type_map = user_model.get("type_map") or []
    validate_apumd_target_type_map(apumd_type_map)
    validate_apumd_target_type_map(model_type_map)
    jdata_model["type_map"] = apumd_type_map or model_type_map
    config.init_from_jdata(jdata_apumd)
    config.init_from_deepmd_input(jdata_model)
    config.init_train_mode("cnn")
    model = config.get_model_jdata()
    zbl = {key: user_model[key] for key in ZBL_MODEL_KEYS if key in user_model}
    if "use_srtab" in zbl:
        table = zbl["use_srtab"]
        if not os.path.isabs(table):
            table = os.path.join(os.path.dirname(os.path.abspath(fn)), table)
        if not os.path.isfile(table):
            raise FileNotFoundError(f"model.use_srtab table not found: {table}")
        rmin = float(zbl.get("sw_rmin", 0.0))
        rmax = float(zbl.get("sw_rmax", 0.0))
        if not (0 < rmin < rmax < float(jdata_model["descriptor"]["rcut"])):
            raise ValueError(
                "ZBL switch must satisfy 0 < sw_rmin < sw_rmax < apumd.rcut; "
                f"got sw_rmin={rmin}, sw_rmax={rmax}, "
                f"rcut={jdata_model['descriptor']['rcut']}"
            )
        zbl["use_srtab"] = table
    model.update(zbl)
    jdata["model"] = model
    jdata["apumd"] = config.get_apumd_jdata()


def normalized_input_qnn(
    jdata: dict, PATH_QNN: str, CONFIG_CNN: str, WEIGHT_CNN: str, MAP_CNN: str
) -> str:
    r"""Normalize a input script file for quantize neural network."""
    jdata_apumd = copy.deepcopy(jdata_deepmd_input_tmp["apumd"])
    jdata_apumd["enable"] = True
    jdata_apumd["version"] = apumd_cfg.version
    jdata_apumd["max_nnei"] = apumd_cfg.max_nnei
    jdata_apumd["fea_size"] = apumd_cfg.fea_size
    jdata_apumd["net_size"] = apumd_cfg.net_size
    jdata_apumd["config_file"] = CONFIG_CNN
    jdata_apumd["weight_file"] = WEIGHT_CNN
    jdata_apumd["map_file"] = MAP_CNN
    jdata_apumd["numb_fparam"] = apumd_cfg.numb_fparam
    apumd_cfg.init_from_jdata(jdata_apumd)
    apumd_cfg.init_train_mode("qnn")
    jdata["apumd"] = apumd_cfg.get_apumd_jdata()
    # training
    jdata2 = jdata["training"]
    jdata2["disp_file"] = os.path.join(PATH_QNN, os.path.split(jdata2["disp_file"])[1])
    jdata2["save_ckpt"] = os.path.join(PATH_QNN, os.path.split(jdata2["save_ckpt"])[1])
    jdata["training"] = jdata2
    return jdata


def train_apumd(
    *,
    INPUT: str,
    init_model: str | None,
    restart: str | None,
    init_frz_model: str | None = None,
    skip_neighbor_stat: bool = False,
    **kwargs: Any,
) -> None:
    # test input
    if not os.path.exists(INPUT):
        log.warning(f"The input script {INPUT} does not exist")
    # STEP1
    PATH_CNN = "apumd"
    CONFIG_CNN = os.path.join(PATH_CNN, "config.npy")
    INPUT_CNN = os.path.join(PATH_CNN, "train.json")
    WEIGHT_CNN = os.path.join(PATH_CNN, "weight.npy")
    FRZ_MODEL_CNN = os.path.join(PATH_CNN, "frozen_model.pb")
    MAP_CNN = os.path.join(PATH_CNN, "map.npy")
    LOG_CNN = os.path.join(PATH_CNN, "train.log")
    MODEL_CNN = os.path.join(PATH_CNN, "model.pb")

    # A fresh training directory has no previous configuration to remove.
    Path(CONFIG_CNN).unlink(missing_ok=True)
    jdata_s1 = normalized_input(INPUT, PATH_CNN, CONFIG_CNN)
    FioDic().save(INPUT_CNN, jdata_s1)
    apumd_cfg.save(CONFIG_CNN)
    # train cnn
    jdata_train_s1 = copy.deepcopy(jdata_cmd_train)
    jdata_train_s1["INPUT"] = INPUT_CNN
    jdata_train_s1["log_path"] = LOG_CNN
    jdata_train_s1["init_model"] = init_model
    jdata_train_s1["init_frz_model"] = init_frz_model
    jdata_train_s1["restart"] = restart
    jdata_train_s1["skip_neighbor_stat"] = skip_neighbor_stat
    # The shared trainer seeds the data sampler. The implicit type embedding
    # also needs a graph seed when the user requests reproducible training.
    seed = jdata_s1["training"].get("seed")
    try:
        if seed is not None:
            tf.set_random_seed(seed)
        train(**jdata_train_s1)
    finally:
        tf.reset_default_graph()
    # freeze
    jdata_freeze_s1 = copy.deepcopy(jdata_cmd_freeze)
    jdata_freeze_s1["checkpoint_folder"] = PATH_CNN
    jdata_freeze_s1["output"] = FRZ_MODEL_CNN
    jdata_freeze_s1["apumd_weight"] = WEIGHT_CNN
    freeze(**jdata_freeze_s1)
    tf.reset_default_graph()
    # map table
    jdata_map_s1 = {
        "apumd_config": CONFIG_CNN,
        "apumd_weight": WEIGHT_CNN,
        "apumd_map": MAP_CNN,
    }
    mapt(**jdata_map_s1)
    tf.reset_default_graph()

    # STEP2
    # PATH_QNN = "apumd_cnn"
    # CONFIG_QNN = os.path.join(PATH_QNN, "config.npy")
    # INPUT_QNN = os.path.join(PATH_QNN, "train.json")
    # WEIGHT_QNN = os.path.join(PATH_QNN, "weight.npy")
    # FRZ_MODEL_QNN = os.path.join(PATH_QNN, "frozen_model.pb")
    # MODEL_QNN = os.path.join(PATH_QNN, "model.pb")
    # LOG_QNN = os.path.join(PATH_QNN, "train.log")

    # normailize input file
    # jdata_s2 = normalized_input(INPUT, PATH_CNN, CONFIG_CNN)
    # jdata_s2 = normalized_input_qnn(jdata_s1, PATH_QNN, CONFIG_CNN, WEIGHT_CNN, MAP_CNN)
    # for key in ["numb_steps", "num_steps", "num_step", "numb_step", "stop_batch"]:
    #     if key in jdata_s2.get("training", {}):
    #         jdata_s2["training"][key] = 0
    #         break
    # FioDic().save(INPUT_QNN, jdata_s2)
    # apumd_cfg.save(CONFIG_QNN)
    # # train qnn
    # jdata_train_s2 = copy.deepcopy(jdata_cmd_train)
    # jdata_train_s2["INPUT"] = INPUT_QNN
    # jdata_train_s2["log_path"] = LOG_QNN
    # jdata_train_s2["skip_neighbor_stat"] = skip_neighbor_stat
    # train(**jdata_train_s2)
    # tf.reset_default_graph()
    # # freeze
    # jdata_freeze_s2 = copy.deepcopy(jdata_cmd_freeze)
    # jdata_freeze_s2["checkpoint_folder"] = PATH_QNN
    # jdata_freeze_s2["output"] = FRZ_MODEL_QNN
    # jdata_freeze_s2["apumd_weight"] = WEIGHT_QNN
    # freeze(**jdata_freeze_s2)
    # tf.reset_default_graph()
    # wrap
    # jdata_wrap_s2 = {
    #     "apumd_config": CONFIG_QNN,
    #     "apumd_weight": WEIGHT_QNN,
    #     "apumd_map": MAP_CNN,
    #     "apumd_model": MODEL_QNN,
    # }

    jdata_wrap_s2 = {
        "apumd_config": CONFIG_CNN,
        "apumd_weight": WEIGHT_CNN,
        "apumd_map": MAP_CNN,
        "apumd_model": MODEL_CNN,
    }
    wrap(**jdata_wrap_s2)
    tf.reset_default_graph()

    log.info("APUMD training completed: s1 → s2 pipeline finished.")
