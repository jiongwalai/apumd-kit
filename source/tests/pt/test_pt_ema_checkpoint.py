# SPDX-License-Identifier: LGPL-3.0-or-later
"""EMA checkpoints and their on-disk layout.

Exercise the shared PyTorch EMA implementation and the regular and EMA
checkpoint layouts of the PyTorch trainer.
"""

import importlib.util
import tempfile
import unittest
from collections.abc import (
    Iterator,
)
from pathlib import (
    Path,
)

import pytest

from deepmd.dpmodel.train import (
    CheckpointStore,
    build_checkpoint_stores,
    resolve_keep_ckpt_count,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch

    @pytest.fixture(autouse=True)
    def _cpu_device() -> Iterator[None]:
        with torch.device("cpu"):
            yield


class TestCheckpointLayout(unittest.TestCase):
    """Where checkpoints land and how many of them survive."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_numbered_names_without_save_dir(self) -> None:
        store, ema_store = build_checkpoint_stores(
            {"save_ckpt": "model.ckpt"},
            num_steps=100,
            ema_prefix="model_ema.ckpt",
        )
        self.assertEqual(store.path_for(1000), Path("model.ckpt-1000.pt"))
        self.assertEqual(ema_store.path_for(1000), Path("model_ema.ckpt-1000.pt"))

    def test_save_dir_receives_both_families(self) -> None:
        save_dir = self.tmp / "models"
        store, ema_store = build_checkpoint_stores(
            {"save_ckpt": "model.ckpt", "save_dir": str(save_dir)},
            num_steps=100,
            ema_prefix="model_ema.ckpt",
        )
        self.assertTrue(save_dir.is_dir())
        self.assertEqual(store.path_for(10), save_dir / "model.ckpt-10.pt")
        self.assertEqual(ema_store.path_for(10), save_dir / "model_ema.ckpt-10.pt")
        # The symlinks stay next to the prefix, not in save_dir.
        self.assertEqual(store.prefix, Path("model.ckpt"))

    def test_ema_keep_inherits_max_ckpt_keep(self) -> None:
        store, ema_store = build_checkpoint_stores(
            {"save_ckpt": "model.ckpt", "max_ckpt_keep": 4},
            num_steps=100,
            ema_prefix="model_ema.ckpt",
        )
        self.assertEqual(store.max_keep, 4)
        self.assertEqual(ema_store.max_keep, 4)

    def test_ema_ckpt_keep_overrides(self) -> None:
        store, ema_store = build_checkpoint_stores(
            {"save_ckpt": "model.ckpt", "max_ckpt_keep": 4, "ema_ckpt_keep": 2},
            num_steps=100,
            ema_prefix="model_ema.ckpt",
        )
        self.assertEqual(store.max_keep, 4)
        self.assertEqual(ema_store.max_keep, 2)

    def test_ckpt_keep_ratio_overrides_both(self) -> None:
        store, ema_store = build_checkpoint_stores(
            {
                "save_ckpt": "model.ckpt",
                "max_ckpt_keep": 5,
                "ema_ckpt_keep": 2,
                "save_freq": 1000,
                "ckpt_keep_ratio": 0.1,
            },
            num_steps=3478900,
            ema_prefix="model_ema.ckpt",
        )
        expected = resolve_keep_ckpt_count(0.1, 3478900, 1000)
        self.assertEqual(expected, 348)
        self.assertEqual(store.max_keep, expected)
        self.assertEqual(ema_store.max_keep, expected)

    def test_keep_count_formula(self) -> None:
        self.assertIsNone(resolve_keep_ckpt_count(None, 100, 10))
        self.assertEqual(resolve_keep_ckpt_count(0.5, 100, 10), 5)
        # ceil(100 / 30) = 4 checkpoints, 10% of them is 0.4 -> 1
        self.assertEqual(resolve_keep_ckpt_count(0.1, 100, 30), 1)
        self.assertEqual(resolve_keep_ckpt_count(0.0, 100, 10), 1)

    def test_prune_keeps_newest_window(self) -> None:
        store = CheckpointStore(self.tmp / "model.ckpt", max_keep=3)
        for step in (100, 200, 300, 400):
            store.path_for(step).write_text(str(step))
        store.prune(store.path_for(400))
        self.assertEqual(
            sorted(p.name for p in self.tmp.glob("model.ckpt-*.pt")),
            ["model.ckpt-200.pt", "model.ckpt-300.pt", "model.ckpt-400.pt"],
        )

    def test_prune_drops_checkpoints_of_a_longer_earlier_run(self) -> None:
        store = CheckpointStore(self.tmp / "model.ckpt", max_keep=2)
        for step in (500, 600):
            store.path_for(step).write_text(str(step))
        store.path_for(400).write_text("400")
        store.prune(store.path_for(400))
        self.assertEqual(
            sorted(p.name for p in self.tmp.glob("model.ckpt-*.pt")),
            ["model.ckpt-400.pt"],
        )

    def test_publish_points_prefix_and_pointer_at_checkpoint(self) -> None:
        store = CheckpointStore(
            self.tmp / "model.ckpt", max_keep=5, pointer_file=self.tmp / "checkpoint"
        )
        latest = store.path_for(300)
        latest.write_text("weights")
        store.publish(latest)
        self.assertEqual((self.tmp / "checkpoint").read_text(), str(latest))
        self.assertTrue((self.tmp / "model.ckpt.pt").exists())


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestModelEMA(unittest.TestCase):
    """EMA arithmetic and its checkpoint round trip."""

    def setUp(self) -> None:
        import torch

        from deepmd.pt_expt.train.ema import (
            ModelEMA,
        )

        self.torch = torch
        self.ModelEMA = ModelEMA
        torch.manual_seed(0)
        # float64 keeps the 1e-12 tolerance of the recursion meaningful.
        self.model = torch.nn.Sequential(
            torch.nn.Linear(3, 2), torch.nn.LayerNorm(2)
        ).double()

    def _reference_ema(self, shadow: dict, model: dict, decay: float) -> dict:
        return {
            name: decay * shadow[name] + (1.0 - decay) * model[name] for name in shadow
        }

    def _params(self) -> dict:
        return {name: p.detach().clone() for name, p in self.model.named_parameters()}

    def test_prefix_naming(self) -> None:
        from deepmd.pt_expt.train.ema import (
            get_ema_checkpoint_prefix,
        )

        self.assertEqual(get_ema_checkpoint_prefix("model.ckpt"), "model_ema.ckpt")
        self.assertEqual(
            get_ema_checkpoint_prefix("models/model.ckpt"), "models/model_ema.ckpt"
        )

    def test_recursion_matches_reference(self) -> None:
        decay = 0.9
        ema = self.ModelEMA(self.model, decay=decay)
        expected = self._params()
        for _ in range(3):
            with self.torch.no_grad():
                for param in self.model.parameters():
                    param.add_(0.1)
            ema.update()
            expected = self._reference_ema(expected, self._params(), decay)
        for name, value in ema.shadow_params.items():
            self.assertLessEqual(
                float((value - expected[name]).abs().max().item()), 1e-12
            )

    def test_save_load_then_one_step_matches(self) -> None:
        decay = 0.95
        ema = self.ModelEMA(self.model, decay=decay)
        for param in self.model.parameters():
            with self.torch.no_grad():
                param.add_(0.2)
        ema.update()

        state = ema.state_dict()
        restored = self.ModelEMA(self.model, decay=decay, state=state)

        for param in self.model.parameters():
            with self.torch.no_grad():
                param.add_(-0.05)
        ema.update()
        restored.update()
        for name, value in ema.shadow_params.items():
            self.assertLessEqual(
                float((value - restored.shadow_params[name]).abs().max().item()), 1e-12
            )

    def test_state_dict_keys(self) -> None:
        from deepmd.pt_expt.train.ema import (
            EMA_DECAY_KEY,
            EMA_MODEL_STATE_KEY,
            EMA_VALIDATION_STATE_KEY,
        )

        state = self.ModelEMA(self.model, decay=0.999).state_dict()
        self.assertEqual(
            set(state), {EMA_DECAY_KEY, EMA_MODEL_STATE_KEY, EMA_VALIDATION_STATE_KEY}
        )
        self.assertEqual(state[EMA_DECAY_KEY], 0.999)
        self.assertEqual(set(state[EMA_MODEL_STATE_KEY]), set(self._params()))

    def test_apply_shadow_restores_live_weights(self) -> None:
        ema = self.ModelEMA(self.model, decay=0.5)
        with self.torch.no_grad():
            for param in self.model.parameters():
                param.add_(0.25)
        live = self._params()
        with ema.apply_shadow(self.model):
            for name, param in self.model.named_parameters():
                self.assertTrue(
                    self.torch.equal(param.detach(), ema.shadow_params[name])
                )
        for name, param in self.model.named_parameters():
            self.assertTrue(self.torch.equal(param.detach(), live[name]))

    def test_mismatched_checkpoint_is_rejected(self) -> None:
        state = self.ModelEMA(self.model, decay=0.9).state_dict()
        other = self.torch.nn.Linear(4, 1)
        with self.assertRaises(KeyError):
            self.ModelEMA(other, decay=0.9, state=state)
        broken = dict(state)
        broken["model"] = {}
        with self.assertRaises(KeyError):
            self.ModelEMA(self.model, decay=0.9, state=broken)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestTrainerEmaCheckpoint(unittest.TestCase):
    """The trainer writes the EMA state next to the live one."""

    def setUp(self) -> None:
        import torch

        from deepmd.dpmodel.train.sharding import (
            ShardingPolicy,
        )
        from deepmd.pt_expt.train.ema import (
            ModelEMA,
        )
        from deepmd.pt.train.training import (
            Trainer,
        )
        from deepmd.pt.train.wrapper import (
            ModelWrapper,
        )

        self.torch = torch
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        model = torch.nn.Sequential(torch.nn.Linear(2, 2))
        trainer = object.__new__(Trainer)  # bypass the data-heavy constructor
        trainer.model = model
        trainer.wrapper = ModelWrapper(model)
        trainer.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer.rank = 0
        trainer.is_distributed = False
        trainer.sharding = ShardingPolicy.from_training_params({}, is_distributed=False)
        trainer.enable_ema = True
        trainer.ema_decay = 0.9
        trainer.model_ema = ModelEMA(model, decay=0.9)
        trainer.ckpt_store = CheckpointStore(
            self.tmp / "model.ckpt", max_keep=2, pointer_file=self.tmp / "checkpoint"
        )
        trainer.ema_ckpt_store = CheckpointStore(
            self.tmp / "model_ema.ckpt", max_keep=2
        )
        self.trainer = trainer

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_regular_checkpoint_carries_ema_state(self) -> None:
        from deepmd.pt_expt.train.ema import (
            EMA_CHECKPOINT_KEY,
        )

        path = self.trainer.ckpt_store.path_for(1)
        self.trainer.save_model(path, lr=0.1, step=0)
        data = self.torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(set(data), {"model", "optimizer", EMA_CHECKPOINT_KEY})
        self.assertEqual(
            set(data[EMA_CHECKPOINT_KEY]["model"]),
            {name for name, _ in self.trainer.model.named_parameters()},
        )
        # The live weights are untouched by the EMA bookkeeping.
        self.assertEqual(
            self.trainer.model[0].weight.tolist(),
            self.trainer.wrapper.state_dict()["model.Default.0.weight"].tolist(),
        )

    def test_ema_checkpoint_holds_shadow_weights_only(self) -> None:
        path = self.trainer.ema_ckpt_store.path_for(1)
        self.trainer.save_ema_model(path, lr=0.1, step=0)
        data = self.torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(set(data), {"model"})
        saved = data["model"]["model.Default.0.weight"]
        self.assertTrue(
            self.torch.equal(saved, self.trainer.model_ema.shadow_params["0.weight"])
        )

    def test_ema_checkpoint_requires_ema(self) -> None:
        self.trainer.model_ema = None
        with self.assertRaises(ValueError):
            self.trainer.save_ema_model(self.tmp / "model_ema.ckpt-1.pt")


if __name__ == "__main__":
    unittest.main()
