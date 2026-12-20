# SPDX-License-Identifier: LGPL-3.0-or-later
"""CLI routing and argument validation of the APUMD PT commands.

``deepmd.main`` imports the backend entry points and
``deepmd.pt`` requires torch.
"""

import pytest

pytest.importorskip("torch")

from deepmd.main import (
    main as dp_main,
)
from deepmd.main import (
    parse_args,
)
from deepmd.pt.apumd.entrypoints.train import (
    _validate_apumd_finetune,
    train_apumd,
)


def test_train_apumd_step_option_defaults_to_all():
    args = parse_args(["train-apumd", "input.json"])
    assert args.command == "train-apumd"
    assert args.step == "all"
    assert not args.skip_neighbor_stat
    assert parse_args(
        ["--pt", "train-apumd", "input.json", "--skip-neighbor-stat"]
    ).skip_neighbor_stat


@pytest.mark.parametrize("stage", ["all", "s1", "s2"])
def test_train_apumd_step_option(stage):
    # The backend selector is a main-parser option, so it must precede the
    # subcommand: ``dp --pt train-apumd ...``, exactly as for other dp commands.
    args = parse_args(["--pt", "train-apumd", "input.json", "-s", stage])
    assert args.backend == "pytorch"
    assert args.step == stage


def test_train_apumd_pt_only_options_are_parsed():
    args = parse_args(
        [
            "--pt",
            "train-apumd",
            "input.json",
            "--finetune",
            "apumd/model.ckpt-1000.pt",
            "--export",
            "pt",
            "--pretrained-cache-dir",
            "cache",
            "--offline",
        ]
    )
    assert args.finetune == "apumd/model.ckpt-1000.pt"
    assert args.export == "pt"
    assert args.pretrained_cache_dir == "cache"
    assert args.offline is True


def test_train_apumd_invalid_step_is_rejected_by_parser():
    with pytest.raises(SystemExit):
        parse_args(["--pt", "train-apumd", "input.json", "-s", "s3"])


def test_mapt_and_wrap_are_registered_for_pt():
    args = parse_args(["--pt", "mapt", "-c", "c.npy", "-w", "w.npy", "-m", "m.npy"])
    assert (args.command, args.backend) == ("mapt", "pytorch")
    assert args.apumd_config == "c.npy"
    args = parse_args(
        [
            "--pt",
            "wrap",
            "-c",
            "c.npy",
            "-w",
            "w.npy",
            "-m",
            "m.npy",
            "-o",
            "model.pb",
        ]
    )
    assert (args.command, args.backend) == ("wrap", "pytorch")
    assert args.apumd_model == "model.pb"


def test_pt_only_options_rejected_for_tf_backend():
    """TF must not silently swallow the PT-only train-apumd options."""
    with pytest.raises(ValueError, match="PyTorch"):
        dp_main(["--tf", "train-apumd", "input.json", "--finetune", "apumd/model.pt"])
    with pytest.raises(ValueError, match="PyTorch"):
        dp_main(["--tf", "train-apumd", "input.json", "--offline"])
    with pytest.raises(ValueError, match="PyTorch"):
        dp_main(["--tf", "train-apumd", "input.json", "--export", "pt"])
    with pytest.raises(ValueError, match="--step s2"):
        dp_main(["--tf", "train-apumd", "input.json", "--step", "s2"])


def test_train_apumd_rejects_unknown_step():
    with pytest.raises(ValueError, match="--step"):
        train_apumd(INPUT="missing.json", init_model=None, restart=None, step="s9")


def test_train_apumd_rejects_tf_export():
    with pytest.raises(NotImplementedError, match="export"):
        train_apumd(INPUT="missing.json", init_model=None, restart=None, export="tf")


def test_finetune_rejects_torchscript_and_device_package(tmp_path):
    pth = tmp_path / "frozen.pth"
    pth.write_text("torchscript", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.pt checkpoint"):
        _validate_apumd_finetune(str(pth))

    pb = tmp_path / "model.pb"
    pb.write_bytes(b"\x00" * 8)
    with pytest.raises(ValueError, match=r"\.pt checkpoint"):
        _validate_apumd_finetune(str(pb))

    with pytest.raises(FileNotFoundError):
        _validate_apumd_finetune(str(tmp_path / "nope.pt"))


def test_finetune_accepts_only_apumd_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")

    plain = tmp_path / "plain.pt"
    torch.save({"model": {"weight": torch.zeros(1)}}, plain)
    with pytest.raises(ValueError, match="model_params"):
        _validate_apumd_finetune(str(plain))

    good = tmp_path / "model.ckpt-1000.pt"
    torch.save(
        {"model": {"weight": torch.zeros(1), "_extra_state": {"model_params": {}}}},
        good,
    )
    assert _validate_apumd_finetune(str(good)) == str(good)


def test_finetune_none_is_allowed():
    assert _validate_apumd_finetune(None) is None
