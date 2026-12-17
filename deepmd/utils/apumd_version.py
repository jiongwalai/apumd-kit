# SPDX-License-Identifier: LGPL-3.0-or-later
"""Hardware dimensions shared by the APUMD backend configuration readers."""

#: version -> (fea_size/M1, net_size/FIT_NODE, MAX_NNEI, NSTDM)
VERSION_PARAMS = {
    "1.1.1.0": (32, 128, 128, 32),
    "1.1.2.0": (32, 128, 256, 64),
    "1.1.3.0": (64, 256, 128, 64),
    "1.1.4.0": (64, 256, 256, 128),
    "1.1.5.0": (64, 128, 128, 64),
}
