# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import logging
import os
import struct

import numpy as np

log = logging.getLogger(__name__)

# Callers may pass None explicitly for a missing optional file.
_MISSING = object()


class Fio:
    r"""Basic class for FIO."""

    def exits(self, file_name=""):
        if file_name == "":
            return True
        return os.path.exists(file_name)

    def mkdir(self, path_name="") -> None:
        if not self.exits(path_name):
            os.makedirs(path_name)

    def create_file_path(self, file_name="") -> None:
        pars = file_name.split("/")
        if len(pars) > 0:
            path_name = "/".join(pars[:-1])
            self.mkdir(path_name)

    def is_path(self, path):
        return self.exits(path) and os.path.isdir(path)

    def is_file(self, file_name):
        return self.exits(file_name) and os.path.isfile(file_name)


class FioDic:
    def load(self, file_name="", default_value=_MISSING):
        if file_name.endswith(".json"):
            return FioJsonDic().load(file_name, default_value)
        if file_name.endswith(".npy"):
            return FioNpyDic().load(file_name, default_value)
        return FioNpyDic().load(file_name, default_value)

    def save(self, file_name="", dic={}) -> None:
        if file_name.endswith(".json"):
            FioJsonDic().save(file_name, dic)
        elif file_name.endswith(".npy"):
            FioNpyDic().save(file_name, dic)
        else:
            FioNpyDic().save(file_name, dic)

    def get(self, jdata, key, default_value):
        return jdata[key] if key in jdata else default_value

    def update(self, jdata, jdata_o):
        for key in jdata.keys():
            if key in jdata_o.keys():
                if isinstance(jdata_o[key], dict):
                    jdata_o[key] = self.update(jdata[key], jdata_o[key])
                else:
                    jdata_o[key] = jdata[key]
        return jdata_o


class FioNpyDic:
    def load(self, file_name="", default_value=_MISSING):
        if Fio().exits(file_name):
            log.info("load %s", file_name)
            return np.load(file_name, allow_pickle=True)[0]
        log.warning("can not find %s", file_name)
        return {} if default_value is _MISSING else default_value

    def save(self, file_name="", dic={}) -> None:
        Fio().create_file_path(file_name)
        np.save(file_name, [dic])


class FioJsonDic:
    def load(self, file_name="", default_value=_MISSING):
        if Fio().exits(file_name):
            log.info("load %s", file_name)
            with open(file_name, encoding="utf-8") as fr:
                return json.loads(fr.read())
        log.warning("can not find %s", file_name)
        return {} if default_value is _MISSING else default_value

    def save(self, file_name="", dic={}) -> None:
        log.info("write jdata to %s", file_name)
        Fio().create_file_path(file_name)
        with open(file_name, "w", encoding="utf-8") as fw:
            json.dump(dic, fw, indent=4)


class FioBin:
    def load(self, file_name="", default_value=""):
        if Fio().exits(file_name):
            log.info("load %s", file_name)
            with open(file_name, "rb") as fr:
                return fr.read()
        log.warning("can not find %s", file_name)
        return default_value

    def save(self, file_name: str, data: list[str]) -> None:
        log.info("write binary to %s", file_name)
        Fio().create_file_path(file_name)
        buff = []
        for si in data:
            buff.extend(list(bytearray.fromhex(si))[::-1])
        with open(file_name, "wb") as fp:
            fp.write(struct.pack(f"{len(buff)}B", *buff))


class FioTxt:
    def load(self, file_name="", default_value=_MISSING):
        if Fio().exits(file_name):
            log.info("load %s", file_name)
            with open(file_name, encoding="utf-8") as fr:
                dat = fr.readlines()
            return [d.replace("\n", "") for d in dat]
        log.info("can not find %s", file_name)
        return [] if default_value is _MISSING else default_value

    def save(self, file_name: str = "", data: list = []) -> None:
        log.info("write string to txt file %s", file_name)
        Fio().create_file_path(file_name)
        if isinstance(data, str):
            data = [data]
        with open(file_name, "w", encoding="utf-8") as fw:
            fw.writelines([d + "\n" for d in data])
