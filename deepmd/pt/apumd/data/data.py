# SPDX-License-Identifier: LGPL-3.0-or-later
"""APUMD data constants.

The two templates below are field-by-field identical to the TF ones in
``deepmd/tf/apumd/data/data.py`` (``jdata_config_tmp`` /
``jdata_deepmd_input_tmp``); they are the single source of truth for the
PT implementation.  The historical PT names ``jdata_config`` /
``jdata_deepmd_input`` (and the ``*_v1*`` / ``*_v0`` aliases) are kept so
that existing imports keep working.
"""

from __future__ import annotations

import copy

jdata_sys = {"debug": False}

jdata_config_tmp = {
    "dscp": {
        # basic config from deepmd model
        "sel": 128,
        "rcut": 6.0,
        "rcut_smth": 0.5,
        "neuron": [8, 16, 32],
        "resnet_dt": False,
        "seed": 1,
        "axis_neuron": 4,
        "type_one_side": True,
        # rcut range
        "rc_lim": 0.5,
        "rc_max": 8.0,
        # embedding net size
        "M1": "neuron[-1]",
        "M2": "axis_neuron",
        "SEL": 128,
        "NNODE_FEAS": "(1, neuron)",
        "nlayer_fea": "len(neuron)",
        "same_net": "type_one_side",
        # num neighbor
        "NI": 128,
        "NIDP": "sel",
        "NIX": "2^ceil(ln2(NIDP/1.5))",
        # num type
        "ntype": None,
        "ntype_max": 32,
        # mapping table
        "dmin": 0,
        "smin": -2,
        "smax": 14,
    },
    "fitn": {
        # basic config from deepmd model
        "neuron": [128, 128, 128],
        "resnet_dt": False,
        "seed": 1,
        "NNODE_FITS": "(M1*M2, neuron, 1)",
        "nlayer_fit": "len(neuron)+1",
        "NLAYER": "nlayer_fit",
        "NTAVC": 8,
        "numb_fparam": 0,
    },
    # other input for generate input file
    "dpin": {"type_map": []},
    "size": {
        # atom system size for simulation
        "Na": 4096,
        "NaX": 32768,
        "NAEXT": "Na:nloc+nglb",
        # ntype in build model
        "NTYPE": "ntype_max",
        "NTYPEX": "ntypex_max",
        # model size
        "NH_DATA": [0, 0, 0, 0, 0, 0, 0],
        "NW_DATA": [0, 0, 0, 0, 0, 0, 0],
        "NH_SIM": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    },
    "ctrl": {
        # NSTDM
        "MAX_NNEI": 128,
        "NSTDM": 32,
        "NSTDM_M1": 16,
        "NSTDM_M2": 2,
        "NSEL": "NSTDM",
        "NSADV": "NSTDM+1",
        "VERSION": 1,
        "SUB_VERSION": 1,
        "PATCH_VERSION": 0,
    },
    "nbit": {
        # general
        "NBIT_FLTD": 29,
        "NBIT_FLTS": 1,
        "NBIT_FLTE": 8,
        "NBIT_FLTF": 20,
        "NBIT_FLTM": "1+NBIT_FLTF",
        "NBIT_FLTH": "1+NBIT_FLTM",
        "NBIT_FIXD": 32,
        "NBIT_FIXD_FL": 23,
        # atomic data
        "NBIT_SPE": "ln2(NTYPE_MAX)",
        "NBIT_LST": "ln2(NaX)",
        "NBIT_CRD": 32,
        "NBIT_CRD_FL": 24,
        "NBIT_CRD3": "NBIT_CRD*3",
        "NBIT_ATOM": "NBIT_SPE+NBIT_CRD3",
        "NBIT_ENE": 32,
        "NBIT_ENE_FL": "NBIT_FIT_DATA_FL",
        "NBIT_FRC": 32,
        "NBIT_FRC_FL": 19,
        "NBIT_VRL": 32,
        "NBIT_VRL_FL": 19,
        # network
        "NBIT_FIT_DATA": 27,
        "NBIT_FIT_DATA_FL": 23,
        "NBIT_FIT_SHORT_FL": 19,
        "NBIT_FIT_WEIGHT": 18,
        "NBIT_FIT_DISP": 3,
        "NBIT_FIT_WXDB": 29,
        # middle result
        "NBIT_SEL": "ln2(NSEL)",
        # communication
        "NBIT_SPE_MAX": 8,
        "NBIT_LST_MAX": 16,
        "NBIT_ADDR": 32,
        "NBIT_SYS": 32,
        "NBIT_BYPASS_DATA": 32,
        "NBIT_CFG": 64,
        "NBIT_NET": 72,
        "NBIT_MODEL_HEAD": 32,
        "NBIT_NSTEP": 8,
        # nbit for mapt-version
        "NBIT_IDX_S2G": 9,
        "NBIT_NEIB": 9,
    },
    "end": "",
}

jdata_deepmd_input_tmp = {
    "model": {
        "descriptor": {
            "seed": 1,
            "type": "se_atten",
            "stripped_type_embedding": True,
            "smooth_type_embdding": True,
            "set_davg_zero": False,
            "sel": 128,
            "rcut": 7.0,
            "rcut_smth": 0.5,
            "neuron": [8, 16, 32],
            "type_one_side": True,
            "axis_neuron": 4,
            "resnet_dt": False,
            "attn": 128,
            "attn_layer": 0,
            "attn_dotr": True,
            "attn_mask": False,
        },
        "fitting_net": {
            "seed": 1,
            "neuron": [128, 128, 128],
            "activation_function": "tanh4",
            "resnet_dt": False,
            "numb_fparam": 0,
        },
    },
    "apumd": {
        "version": 1,
        "max_nnei": 128,  # 128 or 256
        "fea_size": 32,  # 32 or 64
        "net_size": 128,  # 128 or 256
        "config_file": "none",
        "weight_file": "none",
        "map_file": "none",
        "numb_fparam": 0,
        "enable": False,
        "seed": [1, 1],
        "restore_descriptor": False,
        "restore_fitting_net": False,
        "quantize_descriptor": False,
        "quantize_fitting_net": False,
    },
    "learning_rate": {
        "type": "exp",
        "decay_steps": 1,
        "start_lr": 1e-10,
        "stop_lr": 1e-10,
    },
    "loss": {
        "start_pref_e": 1,
        "limit_pref_e": 1,
        "start_pref_f": 1,
        "limit_pref_f": 1,
        "start_pref_v": 0,
        "limit_pref_v": 0,
    },
    "training": {
        "seed": 1,
        "stop_batch": 1,
        "disp_file": "lcurve.out",
        "disp_freq": 1,
        "numb_test": 1,
        "save_freq": 1,
        "save_ckpt": "model.ckpt",
        "disp_training": True,
        "time_training": True,
        "profiling": False,
        "training_data": {"systems": "dataset", "set_prefix": "set", "batch_size": 1},
    },
}

# Historical PT names, now pointing at the TF-identical templates.
jdata_config = jdata_config_tmp
jdata_deepmd_input = jdata_deepmd_input_tmp

# Backward-compat aliases (downstream modules import these names).  There is
# no PT-specific variant any more: the model size is derived from the version
# table by ``ApumdConfig.init_config_by_version``.
jdata_config_v1 = jdata_config_tmp
jdata_config_v1_ni128 = copy.deepcopy(jdata_config_tmp)
jdata_config_v1_ni256 = copy.deepcopy(jdata_config_tmp)
jdata_config_v0 = jdata_config_tmp
jdata_deepmd_input_v1 = jdata_deepmd_input_tmp
jdata_deepmd_input_v1_ni128 = copy.deepcopy(jdata_deepmd_input_tmp)
jdata_deepmd_input_v1_ni256 = copy.deepcopy(jdata_deepmd_input_tmp)
jdata_deepmd_input_v0 = jdata_deepmd_input_tmp

jdata_config_v1_ni256["dscp"].update(sel=256, SEL=256, NI=256)
# init_from_config selects the hardware preset before validating sel.
jdata_config_v1_ni256["ctrl"].update(
    SUB_VERSION=2, MAX_NNEI=256, NSTDM=64, NSTDM_M1=32, NSTDM_M2=2
)
jdata_deepmd_input_v1_ni256["model"]["descriptor"]["sel"] = 256
jdata_deepmd_input_v1_ni256["apumd"]["max_nnei"] = 256

# Independent copies for callers that need to mutate a template safely.
jdata_config_ni128 = copy.deepcopy(jdata_config_tmp)
jdata_config_ni256 = copy.deepcopy(jdata_config_v1_ni256)
jdata_deepmd_input_ni128 = copy.deepcopy(jdata_deepmd_input_tmp)
jdata_deepmd_input_ni256 = copy.deepcopy(jdata_deepmd_input_v1_ni256)

APUMD_WELCOME = (
    "    _    ____  _   _ __  __ ____  ",
    "   / \\  |  _ \\| | | |  \\/  |  _ \\ ",
    "  / _ \\ | |_) | | | | |\\/| | | | |",
    " / ___ \\|  __/| |_| | |  | | |_| |",
    "/_/   \\_\\_|    \\___/|_|  |_|____/ ",
)

APUMD_CITATION = (
    "Please read and cite:",
    "Mo et al., npj Comput Mater 8, 107 (2022)",
)
