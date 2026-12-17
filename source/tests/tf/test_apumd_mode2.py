# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from deepmd.tf.env import (
    GLOBAL_TF_FLOAT_PRECISION,
    tf,
)
from deepmd.tf.apumd.data.data import (
    jdata_deepmd_input_tmp,
)
from deepmd.tf.apumd.entrypoints.freeze import (
    save_weight,
)
from deepmd.tf.apumd.entrypoints.mapt import (
    MapTable,
)
from deepmd.tf.apumd.entrypoints.wrap import (
    wrap,
)
from deepmd.tf.apumd.utils.config import (
    apumd_cfg,
)
from deepmd.tf.apumd.utils.fio import (
    FioBin,
    FioNpyDic,
)
from deepmd.tf.train.run_options import (
    RunOptions,
)
from deepmd.tf.train.trainer import (
    DPTrainer,
)
from deepmd.tf.utils.argcheck import (
    normalize,
)
from deepmd.tf.utils.compat import (
    update_deepmd_input,
)

from .common import (
    tests_path,
)


class TestApumdEntrypointsV1(unittest.TestCase):
    """Exercise the release's mode-2 tables with their original reference data."""

    def setUp(self) -> None:
        super().setUp()
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name)
        self.shared = tests_path / "nvnmd" / "ref"
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(work.name)
        self.addCleanup(tf.reset_default_graph)
        # Mapping mutates the template and global configuration in place.
        for state in (jdata_deepmd_input_tmp, vars(apumd_cfg)):
            self.addCleanup(state.update, copy.deepcopy(state))
            self.addCleanup(state.clear)

    def _build_map(self) -> None:
        config_file = str(tests_path / "apumd" / "ref" / "config_v1_cnn.npy")
        weight_file = str(self.shared / "weight_v1_cnn.npy")
        map_file = str(self.out / "map_v1_cnn.npy")
        # mapt
        map_obj = MapTable(config_file, weight_file, map_file)
        self.assertEqual(map_obj.Gs_Gt_mode, 2)
        mapt = map_obj.build_map()
        #
        N = 32
        x = np.reshape(np.arange(N) / N * (8.0**2), [-1, 1])
        pred = map_obj.mapping2(x, {"s": mapt["s"]}, mapt["cfg_u2s"])
        pred = np.reshape(pred["s"], [-1])
        ref_dout = [
            0.00000000e00,
            6.91349983e-01,
            4.57859278e-01,
            3.41713428e-01,
            2.65847921e-01,
            2.10568190e-01,
            1.68022156e-01,
            1.34273767e-01,
            1.07042134e-01,
            8.48655105e-02,
            6.67345524e-02,
            5.19118309e-02,
            3.98336947e-02,
            3.00542116e-02,
            2.22101510e-02,
            1.59987062e-02,
            1.11625344e-02,
            7.47933984e-03,
            4.75455448e-03,
            2.81585380e-03,
            1.50913559e-03,
            6.95408788e-04,
            2.48396304e-04,
            5.26262156e-05,
            1.91306754e-06,
            0.00000000e00,
            0.00000000e00,
            0.00000000e00,
            0.00000000e00,
            0.00000000e00,
            0.00000000e00,
            0.00000000e00,
        ]
        np.testing.assert_almost_equal(pred, ref_dout, 8)
        #
        N = 4
        x = np.reshape(np.arange(N) / N * 16, [-1, 1])
        pred = map_obj.mapping2(x, {"g": mapt["g"]}, mapt["cfg_s2g"])
        pred = np.reshape(pred["g"], [-1])
        ref_dout = [
            -2.07704735,
            -0.97189045,
            0.62244892,
            0.13949502,
            -2.37506485,
            0.87449265,
            0.451262,
            1.25518513,
            0.89931679,
            -1.38976192,
            -0.6332736,
            -1.11819935,
            -0.28332901,
            -0.67501926,
            -0.97833729,
            1.50204468,
            -1.55733395,
            -2.39325333,
            0.50640631,
            -0.21376932,
            -2.35564613,
            0.54273939,
            -1.34428024,
            2.64800453,
            1.21231842,
            -1.76567078,
            -1.49742508,
            0.26832676,
            -0.39404368,
            -0.96163368,
            0.15446472,
            0.80911779,
            -1.97592735,
            -0.863132,
            0.54618216,
            -0.40150189,
            -1.47609806,
            0.73630381,
            1.79491806,
            1.56436443,
            0.61628389,
            -1.10759163,
            -1.38582611,
            -1.38885975,
            0.72347689,
            -0.70347071,
            0.62401438,
            1.978302,
            -1.64212608,
            -2.15452957,
            0.2315408,
            0.07660317,
            -0.9554534,
            0.29101682,
            0.15927005,
            2.78246689,
            1.15491581,
            -1.55593395,
            -1.877285,
            -0.1226362,
            0.34770393,
            -1.12232018,
            1.63235283,
            1.44036198,
            -1.54117966,
            0.20576489,
            0.79139519,
            -1.11072445,
            -0.80872631,
            0.56829643,
            2.01862144,
            1.87240219,
            0.26001167,
            -0.07675433,
            -1.93655872,
            -1.41182232,
            1.5522871,
            -0.44892907,
            1.24660492,
            2.25927734,
            -1.65150547,
            -1.01702976,
            0.26624179,
            -0.06200758,
            0.49566174,
            0.32353592,
            0.52009106,
            2.78927612,
            1.01951885,
            -0.07889676,
            -2.12800598,
            -0.25314736,
            1.01961136,
            -0.87592697,
            1.90290642,
            2.03822136,
            -1.4054985,
            0.8200779,
            0.85752344,
            -1.3037796,
            -0.71740198,
            0.46695948,
            1.96389294,
            1.9928503,
            0.08252192,
            0.40721178,
            -2.2100296,
            -1.3471117,
            1.75219727,
            -0.33846688,
            1.36572742,
            2.28229713,
            -1.75278759,
            -0.46196413,
            0.28469372,
            -0.09539658,
            0.79652452,
            0.3799665,
            0.48132539,
            2.78080368,
            0.90426683,
            0.70287418,
            -2.30566406,
            -0.21917057,
            1.23096085,
            -0.74176168,
            1.89975643,
            2.24079514,
        ]
        np.testing.assert_almost_equal(pred, ref_dout, 8)

    def test_mapt_cnn_v1(self) -> None:
        self._build_map()

    def test_model_qnn_v1(self) -> None:
        self._build_map()

        tf.reset_default_graph()
        # open APUMD
        jdata_cf = jdata_deepmd_input_tmp["apumd"]
        jdata_cf["config_file"] = str(
            tests_path / "apumd" / "ref" / "config_v1_cnn.npy"
        )
        jdata_cf["weight_file"] = str(self.shared / "weight_v1_cnn.npy")
        jdata_cf["map_file"] = str(self.out / "map_v1_cnn.npy")
        jdata_cf["enable"] = True
        apumd_cfg.init_from_jdata(jdata_cf)
        apumd_cfg.init_train_mode("qnn")
        # build trainer
        ntype = apumd_cfg.dscp["ntype"]
        jdata = apumd_cfg.get_deepmd_jdata()
        run_opt = RunOptions(log_path=None, log_level=20)
        jdata = update_deepmd_input(jdata, warning=True, dump="input_v2_compat.json")
        jdata["model"]["type_embedding"] = {}
        jdata = normalize(jdata)
        jdata["model"]["type_embedding"].update(
            {"activation_function": None, "use_tebd_bias": True}
        )
        self.trainer = DPTrainer(jdata, run_opt, False)
        self.model = self.trainer.model
        # place holder
        dic_ph = {}
        dic_ph["coord"] = tf.placeholder(GLOBAL_TF_FLOAT_PRECISION, [None], "t_coord")
        dic_ph["box"] = tf.placeholder(GLOBAL_TF_FLOAT_PRECISION, [None], "t_box")
        dic_ph["type"] = tf.placeholder(tf.int32, [None], name="t_type")
        dic_ph["natoms_vec"] = tf.placeholder(tf.int32, [ntype + 2], name="t_natoms")
        dic_ph["default_mesh"] = tf.placeholder(tf.int32, [None], name="t_mesh")
        dic_ph["is_training"] = tf.placeholder(tf.bool)
        # build model
        self.model_pred = self.model.build(
            dic_ph["coord"],
            dic_ph["type"],
            dic_ph["natoms_vec"],
            dic_ph["box"],
            dic_ph["default_mesh"],
            dic_ph,
            frz_model=None,
            suffix="",
            reuse=False,
        )
        # get feed_dict
        crd_file = str(self.shared / "coord.npy")
        box_file = str(self.shared / "box.npy")
        type_file = str(self.shared / "type.raw")
        coord_dat = np.reshape(np.load(crd_file), [-1])
        box_dat = np.reshape(np.load(box_file), [-1])
        type_dat = np.int32(np.reshape(np.loadtxt(type_file), [-1]))
        natoms_vec_dat = np.int32([216, 216, 108, 108])
        mesh_dat = np.int32(np.array([0, 0, 0, 2, 2, 2]))

        feed_dict = {
            dic_ph["coord"]: coord_dat,
            dic_ph["box"]: box_dat,
            dic_ph["type"]: type_dat,
            dic_ph["natoms_vec"]: natoms_vec_dat,
            dic_ph["default_mesh"]: mesh_dat,
        }
        #
        sess = tf.Session()
        self.addCleanup(sess.close)
        sess.run(tf.global_variables_initializer())
        # get tensordic
        keys = "o_descriptor,o_rmat,o_energy".split(",")
        tensordic = {}
        graph = tf.get_default_graph()
        for key in keys:
            tensordic[key] = graph.get_tensor_by_name(key + ":0")
        # get value
        valuelist = sess.run(list(tensordic.values()), feed_dict=feed_dict)
        valuedic = dict(zip(tensordic.keys(), valuelist))
        # test
        # o_descriptor
        idx = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192])
        pred = np.reshape(valuedic["o_descriptor"], [-1])
        ref_dout = [
            0.06811976,
            -0.05252528,
            0.0639708,
            0.04032826,
            0.09842145,
            0.06800854,
            0.06667721,
            0.09088826,
            0.05695295,
            0.106408,
            0.06601942,
            0.04956532,
            0.05257654,
            0.07719779,
        ]
        np.testing.assert_almost_equal(pred[idx], ref_dout, 8)
        # o_rmat
        pred = np.reshape(valuedic["o_rmat"], [-1])
        ref_dout = [
            2.08768272,
            -1.0802269,
            7.82283401,
            8.53259277,
            11.98665619,
            15.26974487,
            25.43397522,
            36.61801147,
            0.0,
            6.82917404,
            7.45996857,
            6.59498215,
            6.65272522,
            5.89738083,
        ]
        np.testing.assert_almost_equal(pred[idx], ref_dout, 8)
        # o_energy
        pred = valuedic["o_energy"]
        ref_dout = [-13.23571336]
        np.testing.assert_almost_equal(pred, ref_dout, 8)
        # test freeze
        weight_file1 = str(self.shared / "weight_v1_cnn.npy")
        weight_file2 = str(self.out / "weight_v1_qnn.npy")
        save_weight(sess, weight_file2)

        d1 = FioNpyDic().load(weight_file1)
        d2 = FioNpyDic().load(weight_file2)
        keys = [
            "type_embed_net.matrix_1",
            "type_embed_net.bias_1",
            "descrpt_attr.t_avg",
            "descrpt_attr.t_std",
            "layer_0.tweight",
            "layer_0.matrix_1",
            "layer_0.bias",
            "layer_1.matrix",
            "layer_1.bias",
            "layer_2.matrix",
            "layer_2.bias",
            "final_layer.matrix",
            "final_layer.bias",
        ]
        self.assertNotIn("layer_0.fweight", d1)
        self.assertEqual(d2["layer_0.fweight"].shape, (0, 128))
        for key in keys:
            # APUMD exports the old matrix_1 checkpoint under its graph name.
            exported_key = "layer_0.matrix" if key == "layer_0.matrix_1" else key
            pred = d2[exported_key]
            ref_dout = d1[key]
            np.testing.assert_almost_equal(pred, ref_dout, 8)

    def test_wrap_qnn_v1(self) -> None:
        self._build_map()

        tf.reset_default_graph()
        jdata = {}
        # The wrapper writes the table dimensions back into its input config.
        ref_config = tests_path / "apumd" / "ref" / "config_v1_cnn.npy"
        config = self.out / ref_config.name
        config.write_bytes(ref_config.read_bytes())
        jdata["apumd_config"] = str(config)
        jdata["apumd_weight"] = str(self.shared / "weight_v1_cnn.npy")
        jdata["apumd_map"] = str(self.out / "map_v1_cnn.npy")
        jdata["apumd_model"] = str(self.out / "model_v1_qnn.pb")
        wrap(**jdata)
        # test
        data = FioBin().load(jdata["apumd_model"])
        idx = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
        idx = [i + 128 * 4 for i in idx]
        pred = [data[i] for i in idx]
        red_dout = [1, 242, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 254, 95, 24, 176]
        np.testing.assert_equal(pred, red_dout)
