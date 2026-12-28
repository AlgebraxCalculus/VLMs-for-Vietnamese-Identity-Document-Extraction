"""Run guard and resume of scripts/train.py, on a tiny CPU model."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

# By folder: an unrelated installed package may also be called `scripts`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import train

try:
    import peft
    import transformers
except ImportError:
    peft = None


class RunGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "run"

    def checkpoint(self, step, state="{}", optimizer=b"x"):
        path = self.out / f"checkpoint-{step}"
        path.mkdir(parents=True)
        (path / "adapter_model.safetensors").write_bytes(b"x")
        (path / "optimizer.pt").write_bytes(optimizer)
        (path / "scheduler.pt").write_bytes(b"x")
        (path / "trainer_state.json").write_text(state, encoding="utf-8")
        return path

    def test_same_config_continues_other_config_is_refused(self):
        train.claim_output_dir(self.out, {"seed": 1})
        train.claim_output_dir(self.out, {"seed": 1})
        with self.assertRaisesRegex(RuntimeError, "seed: 1 → 2"):
            train.claim_output_dir(self.out, {"seed": 2})

    def test_old_run_without_config_is_not_overwritten(self):
        self.checkpoint(10)
        with self.assertRaises(RuntimeError):
            train.claim_output_dir(self.out, {"seed": 1})

    def test_half_written_checkpoints_are_skipped(self):
        good = self.checkpoint(9)
        self.checkpoint(50, optimizer=b"")
        self.checkpoint(100, state='{"global_st')
        self.assertEqual(train.find_resume_checkpoint(self.out), good)

    def test_nothing_to_resume(self):
        self.assertIsNone(train.find_resume_checkpoint(self.out))


class Processor:
    def save_pretrained(self, out):
        pass


def tiny_model(settings, use_gradient_checkpointing):
    # Base weights stand in for a fixed download; only LoRA may depend on the run seed.
    state = torch.get_rng_state()
    torch.manual_seed(0)
    base = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, max_position_embeddings=32))
    torch.set_rng_state(state)
    base.enable_input_require_grads()
    return peft.get_peft_model(base, peft.LoraConfig(
        r=2, lora_dropout=0.1, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")), Processor()


def collate(features):
    ids = torch.tensor([f["ids"] for f in features])
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}


class Killed(Exception):
    pass


@unittest.skipIf(peft is None, "needs transformers and peft")
class Resume(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        gen = torch.Generator().manual_seed(0)
        for name, n in (("train", 24), ("val", 4)):
            rows = [{"ids": torch.randint(0, 32, (8,), generator=gen).tolist()} for _ in range(n)]
            (self.root / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    def run_train(self, out, seed=1, kill_at=None):
        real_args = transformers.TrainingArguments
        steps = []

        class Watch(transformers.TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                steps.append(state.global_step)

            # After on_save, so the checkpoint of the killed step is complete.
            def on_step_begin(self, args, state, control, **kw):
                if kill_at is not None and state.global_step == kill_at:
                    raise Killed

        class Trainer(transformers.Trainer):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.add_callback(Watch())

        argv = ["train.py", "--model_key", "qwen", "--model_name", "x/tiny", "--epochs", "2",
                "--grad_accum", "2", "--lr", "0.01", "--save_steps", "5", "--seed", str(seed),
                "--train_jsonl", str(self.root / "train.jsonl"),
                "--val_jsonl", str(self.root / "val.jsonl"), "--output_dir", str(self.root / out)]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(train, "check_available", return_value=(True, "")), \
                mock.patch.object(train, "load_model_4bit", tiny_model), \
                mock.patch.object(train, "VLMCollator", lambda **kw: collate), \
                mock.patch.object(transformers, "Trainer", Trainer), \
                mock.patch.object(transformers, "TrainingArguments", lambda **kw: real_args(**{
                    **kw, "bf16": False, "optim": "adamw_torch", "use_cpu": True, "disable_tqdm": True})):
            train.main()
        return steps

    def adapter(self, out):
        from safetensors.torch import load_file
        return load_file(self.root / out / "adapter_model.safetensors")

    def assertSameAdapter(self, a, b):
        a, b = self.adapter(a), self.adapter(b)
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            torch.testing.assert_close(a[key], b[key])

    def test_interrupted_run_ends_like_an_uninterrupted_one(self):
        self.assertEqual(self.run_train("full"), list(range(1, 25)))
        # Step 17 is past the first epoch (12), so the best checkpoint must survive too.
        with self.assertRaises(Killed):
            self.run_train("cut", kill_at=17)
        self.assertEqual(self.run_train("cut"), list(range(16, 25)))
        self.assertSameAdapter("full", "cut")

        def history(out):
            state = json.loads((self.root / out / "checkpoint-24" / "trainer_state.json").read_text())
            return state["best_global_step"], [h["eval_loss"] for h in state["log_history"] if "eval_loss" in h]
        self.assertEqual(history("full"), history("cut"))
        self.assertIn(history("full")[0], (12, 24))

        self.assertEqual(self.run_train("cut"), [])  # finished: a rerun trains nothing
        with self.assertRaises(RuntimeError):
            self.run_train("cut", seed=2)

    def test_seed_controls_the_whole_run(self):
        self.run_train("a")
        torch.rand(7)
        self.run_train("b")
        self.run_train("c", seed=2)
        self.assertSameAdapter("a", "b")
        a, c = self.adapter("a"), self.adapter("c")
        self.assertTrue(any(not torch.allclose(a[k], c[k]) for k in a))


if __name__ == "__main__":
    unittest.main()
