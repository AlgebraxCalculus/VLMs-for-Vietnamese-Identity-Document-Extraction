"""OCR + LLM baseline, old against new split, and what a report records. Made-up data."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from PIL import Image

from src.models.vlm_registry import count_image_tokens, resolve
from src.utils import run_info

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import compare_splits  # noqa: E402
import eval_ocr_llm  # noqa: E402


def record(i, name):
    return {"image": f"cccd_front_{i}.png", "conversations": [
        {"value": "<image>"}, {"value": json.dumps({"ho_va_ten": name, "mat_the": "truoc"})}]}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class RunInfo(unittest.TestCase):
    def test_revision_is_read_only_when_it_is_unambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(run_info.snapshot_revision(tmp))
            folder = Path(tmp) / ".cache" / "huggingface" / "download"
            folder.mkdir(parents=True)
            (folder / "config.json.metadata").write_text("a" * 40 + "\netag\n1.0\n")
            self.assertEqual(run_info.snapshot_revision(tmp), "a" * 40)
            (folder / "model.safetensors.metadata").write_text("b" * 40 + "\netag\n1.0\n")
            self.assertIsNone(run_info.snapshot_revision(tmp))

    def test_timing(self):
        self.assertEqual(run_info.timing([4, 1, 2, 3]), {"p50": 2.5, "p95": 4, "mean": 2.5})

    def test_image_tokens(self):
        text = {"input_ids": torch.tensor([[1, 9, 9, 9, 2]])}
        self.assertEqual(count_image_tokens(text, SimpleNamespace(image_token_id=9)), 3)
        tiles = {"input_ids": torch.tensor([[1, 9]]), "aspect_ratio_mask": torch.tensor([[[1, 1, 0, 0]]])}
        config = SimpleNamespace(vision_config=SimpleNamespace(image_size=560, patch_size=14))
        self.assertEqual(count_image_tokens(tiles, config), 2 * 1601)

    def test_both_qwen_sizes_resolve_to_their_own_entry(self):
        self.assertEqual(resolve("/x/models/Qwen2.5-VL-7B-Instruct").key, "qwen7b")
        self.assertEqual(resolve("/x/models/Qwen2.5-VL-3B-Instruct").key, "qwen")


class EvaluateScripts(unittest.TestCase):
    """Whole runs of evaluate.py and eval_baseline.py with stand-ins for model and OCR engine."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write_jsonl(self.root / "test.jsonl", [record(1, "Tên A"), record(2, "Tên B")])
        for i in (1, 2):
            Image.new("RGB", (64, 40)).save(self.root / f"cccd_front_{i}.png")

    def report(self, name):
        return json.loads((self.root / name).read_text(encoding="utf-8"))

    def test_vlm(self):
        import evaluate

        class Inputs(dict):
            input_ids = property(lambda self: self["input_ids"])

            def to(self, device):
                return self

        class Processor:
            def apply_chat_template(self, *args, **kwargs):
                return "x"

            def __call__(self, **kwargs):
                return Inputs(input_ids=torch.tensor([[1, 9, 9, 2]]))

            def batch_decode(self, ids, **kwargs):
                assert ids[0].tolist() == [5, 6]
                return [json.dumps({"ho_va_ten": "Tên A", "mat_the": "truoc"})]

        model = SimpleNamespace(device="cpu", config=SimpleNamespace(image_token_id=9),
                                generate=lambda input_ids, **kw: torch.tensor([[1, 9, 9, 2, 5, 6]]))
        for config, tokens in ((model.config, {"p50": 2.0, "min": 2, "max": 2}), (SimpleNamespace(), None)):
            model.config = config
            argv = ["evaluate", "--zero_shot", "--model_key", "qwen", "--test_jsonl", str(self.root / "test.jsonl"),
                    "--image_root", str(self.root), "--report_path", str(self.root / "r.json")]
            with mock.patch.object(evaluate, "load_eval_model", lambda *a: (model, Processor())), \
                    mock.patch.object(evaluate, "check_available", lambda spec: (True, "ok")), \
                    mock.patch("sys.argv", argv):
                evaluate.main()
            report = self.report("r.json")
            self.assertAlmostEqual(report["field_accuracy"], 3 / 4)
            self.assertEqual(report["n_errors"], 0)
            self.assertEqual(report.get("image_tokens"), tokens)
            self.assertGreaterEqual(report["e2e_latency_ms"]["p50"], report["latency_ms"]["p50"])
            self.assertIn("gpu", report["run"]["environment"])

    def test_ocr_keeps_its_timing_when_only_the_parser_runs_again(self):
        import eval_baseline
        from src.baselines.ocr_engines import OcrLine

        engine = SimpleNamespace(read=lambda image: [OcrLine("Họ và tên: TÊN A", (0, 0, 60, 10))],
                                 warmup=lambda image: None, describe=lambda: {"engine": "x", "det_device": "cpu"})
        argv = ["eval_baseline", "--test_jsonl", str(self.root / "test.jsonl"), "--image_root", str(self.root),
                "--report_path", str(self.root / "eval_paddleocr_front.json")]
        with mock.patch.object(eval_baseline, "check_available", lambda spec: (True, "ok")), \
                mock.patch.object(eval_baseline, "build_engine", lambda *a, **k: engine), \
                mock.patch.object(eval_baseline, "environment", lambda: {"gpu": "Tesla T4"}), \
                mock.patch("sys.argv", argv):
            eval_baseline.main()
        first = self.report("eval_paddleocr_front.json")
        self.assertEqual(first["e2e_latency_ms"], first["latency_ms"])
        cache = self.root / "eval_paddleocr_front_ocr.jsonl"
        self.assertTrue(all(json.loads(line)["ms"] is not None for line in cache.read_text(encoding="utf-8").splitlines()))
        with mock.patch("sys.argv", [*argv, "--ocr_cache", str(cache)]):
            eval_baseline.main()
        again = self.report("eval_paddleocr_front.json")
        self.assertEqual(again["e2e_latency_ms"], first["e2e_latency_ms"])
        self.assertEqual(again["run"]["environment"], {"gpu": "Tesla T4"})
        self.assertEqual(again["run"]["engine_config"]["det_device"], "cpu")


class OcrLlm(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write_jsonl(self.root / "test.jsonl", [record(1, "Tên A"), record(2, "Tên B")])
        write_jsonl(self.root / "eval_paddle_vietocr_front_ocr.jsonl", [
            {"image": f"cccd_front_{i}.png", "ms": 100, "lines": [
                {"text": f"Tên {name}", "box": [60, 0, 90, 10]}, {"text": "Họ và tên:", "box": [0, 0, 50, 10]}]}
            for i, name in ((1, "A"), (2, "B"))])
        self.ocr_report = {"run": {"model_id": "OCR", "image_max_side": 1024, "environment": {"gpu": "cpu"}}}
        self.prompts = []

    def generate(self, system, user, max_new_tokens):
        self.prompts.append(user)
        name = "Tên A" if "Tên A" in user else "sai"
        return f'```json\n{{"ho_va_ten": "{name}", "mat_the": "truoc"}}\n```', 7

    def run_cli(self, *extra):
        (self.root / "eval_paddle_vietocr_front.json").write_text(json.dumps(self.ocr_report), encoding="utf-8")
        with mock.patch.object(eval_ocr_llm, "load_llm", lambda name: (self.generate, "c" * 40)), \
                mock.patch.object(eval_ocr_llm, "environment", lambda: {"gpu": "cpu"}):
            code = eval_ocr_llm.main(["--test_jsonl", str(self.root / "test.jsonl"), "--ocr_cache",
                                      str(self.root / "eval_paddle_vietocr_front_ocr.jsonl"), *extra])
        return code

    def test_report_and_prompt(self):
        self.assertEqual(self.run_cli(), 0)
        report = json.loads((self.root / "eval_paddle_vietocr_llm_front.json").read_text(encoding="utf-8"))
        self.assertEqual((report["run"]["model_key"], report["run"]["mode"]), ("paddle_vietocr_llm", "ocr_llm"))
        self.assertAlmostEqual(report["field_accuracy"], 3 / 4)
        self.assertGreaterEqual(report["e2e_latency_ms"]["p50"], 100)
        self.assertIn("Họ và tên: Tên A", self.prompts[1])  # one printed row, left to right
        self.assertNotIn("Tên B", self.prompts[1])
        self.assertTrue((self.root / "eval_paddle_vietocr_llm_front_preds.jsonl").exists())

    def test_times_of_two_gpus_are_not_added(self):
        self.ocr_report["run"]["environment"]["gpu"] = "Tesla T4"
        self.run_cli()
        report = json.loads((self.root / "eval_paddle_vietocr_llm_front.json").read_text(encoding="utf-8"))
        self.assertNotIn("e2e_latency_ms", report)
        self.assertIn("Tesla T4", report["latency_note"])

    def test_incomplete_cache_is_refused(self):
        write_jsonl(self.root / "test.jsonl", [record(3, "Tên C")])
        self.assertEqual(self.run_cli(), 1)


class CompareSplits(unittest.TestCase):
    def test_seen_and_unseen_cards_are_told_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cards = {1: "a", 2: "a", 3: "b", 4: "c", 5: "s"}
            images = {f"cccd_front_{i}": {"split": "train", "card": c, "origin": "synthetic" if c == "s" else "real"}
                      for i, c in cards.items()}
            (root / "split.json").write_text(json.dumps({"images": images}), encoding="utf-8")
            for split, ids in (("train", [1]), ("val", [4]), ("test", [2, 3, 5])):
                write_jsonl(root / f"{split}.jsonl", [record(i, "x") for i in ids])
            gold = {"ho_va_ten": "x", "mat_the": "truoc"}
            write_jsonl(root / "eval_qwen_ft_front_preds.jsonl", [
                {"image": f"cccd_front_{i}.png", "gold": gold, "pred": gold if i != 3 else {}} for i in (2, 3, 5)])
            (root / "new.json").write_text(json.dumps({"n_images": 9, "n_cards": 7, "runs": {
                "qwen/fine_tuned": {"fa_content": 0.8, "fa_ci": [0.7, 0.9]}}}), encoding="utf-8")
            args = ["--side", "front", "--old_result_dir", tmp, "--old_dataset_dir", tmp, "--manifest",
                    str(root / "split.json"), "--new", str(root / "new.json"), "--out", str(root / "o.md"), "--n_boot", "50"]
            self.assertEqual(compare_splits.main(args), 0)
            text = (root / "o.md").read_text(encoding="utf-8")
            self.assertIn("Thẻ đã có trong train (1 ảnh / 1 thẻ)", text)
            self.assertIn("| qwen | 50.00% [0.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 0.00% [0.00%, 0.00%] | "
                          "80.00% [70.00%, 90.00%] |", text)


if __name__ == "__main__":
    unittest.main()
