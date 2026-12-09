"""Torch-free structural contracts for the optional resource-probe context."""

from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("sequence_memory_fixture",
    Path(__file__).resolve().parents[1] / "event_state/training/sequence_memory.py")
HELPER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HELPER)


class Block:
    def __init__(self, weight):
        self.weight = weight

    def forward(self, value, rope=0, *, gain=1):
        return self.weight * value * gain + rope


def model(*blocks):
    return SimpleNamespace(event_encoder=SimpleNamespace(backbone=SimpleNamespace(blocks=blocks)))


@contextmanager
def fake_torch(*, grad=True):
    calls = []
    torch = ModuleType("torch")
    torch.is_grad_enabled = lambda: grad
    utils = ModuleType("torch.utils")
    cp = ModuleType("torch.utils.checkpoint")

    def checkpoint(function, *args, **kwargs):
        calls.append((function, args, dict(kwargs)))
        assert kwargs.pop("use_reentrant") is False
        assert kwargs.pop("preserve_rng_state") is True
        return function(*args, **kwargs)

    cp.checkpoint = checkpoint
    with patch.dict(sys.modules, {"torch": torch, "torch.utils": utils,
                                 "torch.utils.checkpoint": cp}):
        yield calls


class CheckpointContextTests(unittest.TestCase):
    def test_disabled_needs_neither_model_nor_torch(self):
        with patch.dict(sys.modules, {"torch": None}):
            with HELPER.vit_activation_checkpoint(None, enabled=False) as metadata:
                self.assertFalse(metadata["enabled"])
                self.assertEqual(metadata["block_count"], 0)

    def test_distinct_original_closures_kwargs_and_exact_restoration(self):
        first, second = Block(2), Block(3)
        instance_original = second.forward
        second.forward = instance_original
        with fake_torch() as calls:
            with HELPER.vit_activation_checkpoint(model(first, second)) as metadata:
                first_wrapped, second_wrapped = first.forward, second.forward
                self.assertEqual(first.forward(5, rope=1, gain=2), 21)
                self.assertEqual(second.forward(5, rope=1, gain=2), 31)
                self.assertEqual(metadata["block_count"], 2)
            self.assertNotIn("forward", first.__dict__)
            self.assertIs(second.__dict__["forward"], instance_original)
            # A graph may retain its wrapper after the context has restored it.
            self.assertEqual(first_wrapped(7), 14)
            self.assertEqual(second_wrapped(7), 21)
            self.assertEqual(len(calls), 4)
            self.assertEqual(first_wrapped.__wrapped__.__self__, first)
            self.assertEqual(second_wrapped.__wrapped__.__self__, second)

    def test_exception_restores_all_blocks_and_nested_enable_is_rejected(self):
        first, second = Block(2), Block(3)
        value = model(first, second)
        with fake_torch():
            with self.assertRaisesRegex(ValueError, "fixture"):
                with HELPER.vit_activation_checkpoint(value):
                    with self.assertRaisesRegex(RuntimeError, "already enabled"):
                        with HELPER.vit_activation_checkpoint(value):
                            pass
                    with HELPER.vit_activation_checkpoint(value, enabled=False):
                        self.assertEqual(first.forward(3), 6)
                    raise ValueError("fixture")
        self.assertNotIn("forward", first.__dict__)
        self.assertNotIn("forward", second.__dict__)

    def test_no_grad_calls_original_without_checkpoint(self):
        block = Block(2)
        with fake_torch(grad=False) as calls:
            with HELPER.vit_activation_checkpoint(model(block)):
                self.assertEqual(block.forward(3, rope=1), 7)
            self.assertEqual(calls, [])

    def test_invalid_backbone_is_rejected_before_any_mutation(self):
        block = Block(2)
        for value in (None, model(), model(block, block), model(block, object())):
            with self.subTest(value=value), self.assertRaises(ValueError):
                with HELPER.vit_activation_checkpoint(value):
                    pass
        self.assertNotIn("forward", block.__dict__)
        with self.assertRaises(TypeError):
            with HELPER.vit_activation_checkpoint(model(block), enabled="yes"):
                pass

    def test_partial_install_failure_restores_preceding_blocks(self):
        class RejectForward(Block):
            def __setattr__(self, name, value):
                if name == "forward":
                    raise RuntimeError("read-only forward")
                super().__setattr__(name, value)

        first, second = Block(2), RejectForward(3)
        with fake_torch(), self.assertRaisesRegex(RuntimeError, "read-only forward"):
            with HELPER.vit_activation_checkpoint(model(first, second)):
                pass
        self.assertNotIn("forward", first.__dict__)


if __name__ == "__main__":
    unittest.main()
