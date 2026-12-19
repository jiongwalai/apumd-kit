# SPDX-License-Identifier: LGPL-3.0-or-later
from dargs import (
    Argument,
)


APUMD_MAX_ELEMENT_TYPES = 31
ZBL_MODEL_KEYS = ("use_srtab", "smin_alpha", "sw_rmin", "sw_rmax", "srtab_add_bias")


def validate_apumd_target_type_map(
    type_map: list[str] | tuple[str, ...] | None,
) -> None:
    """Validate the element count of an APUMD training or fine-tuning target."""
    if type_map is None:
        return
    ntypes = len(type_map)
    if ntypes > APUMD_MAX_ELEMENT_TYPES:
        raise ValueError(
            "APUMD training supports at most "
            f"{APUMD_MAX_ELEMENT_TYPES} element types; got {ntypes}."
        )


def apumd_args(fold_subdoc: bool = False) -> Argument:
    doc_version = "configuration the apumd version (1)"
    doc_max_nnei = "configuration the max number of neighbors, 128 or 256"
    doc_net_size_file = "configuration the number of nodes of fitting_net, just can be set as 128 or 256"
    doc_fea_size_file = "configuration the number of output nodes of embedding_net, just can be set as 32 or 64"
    doc_seed_file = "random seeds of embedding_net and fitting_net"
    doc_map_file = "A file containing the mapping tables to replace the calculation of embedding nets"
    doc_config_file = "A file containing the parameters about how to implement the model in certain hardware"
    doc_weight_file = "a *.npy file containing the weights of the model"
    doc_enable = "enable the apumd training"
    doc_restore_descriptor = (
        "enable to restore the parameter of embedding_net from weight.npy"
    )
    doc_restore_fitting_net = (
        "enable to restore the parameter of fitting_net from weight.npy"
    )
    doc_quantize_descriptor = "enable the quantizatioin of descriptor"
    doc_quantize_fitting_net = "enable the quantizatioin of fitting_net"
    doc_numb_fparam = "The dimension of frame parameters used by APUMD fitting net."
    doc_mod = (
        "training artifact mode: 'cnn' (default; two-stage QNN fine-tuning via "
        "qnn_numb_steps) or 'qnn' (one-step QNN device package straight after "
        "the CNN training pass, TensorFlow parity)"
    )
    args = [
        Argument("version", int, optional=False, default=0, doc=doc_version),
        Argument("mod", str, optional=True, default="cnn", doc=doc_mod),
        Argument("max_nnei", int, optional=False, default=128, doc=doc_max_nnei),
        Argument("fea_size", int, optional=False, default=32, doc=doc_fea_size_file),
        Argument("net_size", int, optional=False, default=128, doc=doc_net_size_file),
        Argument("seed", list, optional=False, default=[1, 1], doc=doc_seed_file),
        Argument("map_file", str, optional=False, default="none", doc=doc_map_file),
        Argument(
            "config_file", str, optional=False, default="none", doc=doc_config_file
        ),
        Argument(
            "weight_file", str, optional=False, default="none", doc=doc_weight_file
        ),
        Argument("enable", bool, optional=False, default=False, doc=doc_enable),
        Argument(
            "restore_descriptor",
            bool,
            optional=False,
            default=False,
            doc=doc_restore_descriptor,
        ),
        Argument(
            "restore_fitting_net",
            bool,
            optional=False,
            default=False,
            doc=doc_restore_fitting_net,
        ),
        Argument(
            "quantize_descriptor",
            bool,
            optional=False,
            default=False,
            doc=doc_quantize_descriptor,
        ),
        Argument(
            "quantize_fitting_net",
            bool,
            optional=False,
            default=False,
            doc=doc_quantize_fitting_net,
        ),
        Argument("numb_fparam", int, optional=True, default=0, doc=doc_numb_fparam),
    ]

    doc_apumd = "The apumd options."
    return Argument(
        "apumd", dict, args, [], optional=True, doc=doc_apumd, fold_subdoc=fold_subdoc
    )
