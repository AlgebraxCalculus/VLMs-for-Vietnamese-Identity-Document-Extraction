"""Statistics by card and merging of seeds. All identities here are made up."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.utils import card_stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import compare_seeds as cmp  # noqa: E402

FIELDS = ("so_cccd", "ho_va_ten", "mat_the")


def gold(i):
    return {"so_cccd": f"{i:012d}", "ho_va_ten": f"Tên {i}", "mat_the": "truoc"}


def wrong(i, *fields):
    return {k: ("sai" if k in fields else v) for k, v in gold(i).items()}


class CardStats(unittest.TestCase):
    def test_photos_of_one_card_are_one_observation(self):
        # 40 photos of 4 cards: ten copies of a card add no information about other cards.
        few = (np.array([10., 0., 10., 10.]), np.full(4, 10.))
        many = (np.tile([1., 0., 1., 1.], 10), np.ones(40))
        width = lambda c, t: np.ptp(st.bootstrap_ci(c, t, st.card_draws(len(c), 4000, 1)))
        self.assertGreater(width(*few), 2 * width(*many))

    def test_interval_of_equal_scores_is_a_point(self):
        lo, hi = st.bootstrap_ci(np.full(5, 3.), np.full(5, 4.), st.card_draws(5, 500, 1))
        self.assertAlmostEqual(lo, 0.75)
        self.assertAlmostEqual(hi, 0.75)

    def test_sign_flip(self):
        self.assertEqual(st.sign_flip_p(np.zeros(9), 500, 1), 1.0)
        self.assertLess(st.sign_flip_p(np.ones(20), 5000, 1), 0.001)
        self.assertGreater(st.sign_flip_p(np.array([1., -1.] * 10), 5000, 1), 0.9)
        # Three cards can never give p below 2/8, however large the gap.
        self.assertGreater(st.sign_flip_p(np.full(3, 50.), 5000, 1), 0.2)

    def test_sign_flip_false_alarm_rate(self):
        rng = np.random.default_rng(7)
        p = [st.sign_flip_p(rng.normal(size=30), 400, i) for i in range(400)]
        self.assertLess(np.mean(np.array(p) < 0.05), 0.09)

    def test_holm(self):
        self.assertEqual([round(p, 3) for p in st.holm([0.04, 0.01, 0.03])], [0.06, 0.03, 0.06])
        self.assertEqual(st.holm([]), [])

    def test_seed_spread(self):
        self.assertIsNone(st.seed_spread([0.9]))
        self.assertAlmostEqual(st.seed_spread([0.8, 0.9, 1.0]), 0.1)


class CompareSeeds(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.n = 24  # two photos for each of 12 cards
        images = {f"cccd_front_{i}": {"split": "test", "card": f"card_{i // 2:04d}", "origin": "real"}
                  for i in range(self.n)}
        images["cccd_front_900"] = {"split": "train", "card": "card_0900", "origin": "real"}
        images["cccd_back_1"] = {"split": "test", "card": "card_0000", "origin": "real"}
        (self.root / "split.json").write_text(json.dumps({"images": images}), encoding="utf-8")
        self.write_test(range(self.n))

    def write_test(self, ids):
        with open(self.root / "test.jsonl", "w", encoding="utf-8") as f:
            for i in ids:
                f.write(json.dumps({"image": f"cccd_front_{i}.png", "conversations": [
                    {"value": "<image>"}, {"value": json.dumps(gold(i))}]}) + "\n")

    def write_run(self, folder, model, mode, bad, ids=None, **info):
        ids = range(self.n) if ids is None else ids
        path = self.root / "res" / folder / "front"
        path.mkdir(parents=True, exist_ok=True)
        stem = f"eval_{model}_{mode}_front"
        run = {"model_key": model, "mode": mode, "image_max_side": 1024, **info}
        (path / f"{stem}.json").write_text(json.dumps({"run": run, "json_parse_rate": 1.0}), encoding="utf-8")
        with open(path / f"{stem}_preds.jsonl", "w", encoding="utf-8") as f:
            for i in ids:
                pred = wrong(i, "ho_va_ten") if i in bad else gold(i)
                f.write(json.dumps({"image": f"/content/Front/cccd_front_{i}.png", "pred": pred,
                                    "gold": {"so_cccd": "nhãn cũ"}}) + "\n")

    def run_cli(self, *extra):
        code = cmp.main(["--result_root", str(self.root / "res"), "--side", "front",
                         "--test_jsonl", str(self.root / "test.jsonl"), "--manifest", str(self.root / "split.json"),
                         "--out_dir", str(self.root / "out"), "--n_boot", "2000", "--models", "qwen,internvl", *extra])
        path = self.root / "out" / "comparison_front.json"
        return code, json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def test_seeds_are_averaged_and_gold_comes_from_the_test_file(self):
        self.write_run("seed42", "qwen", "fine_tuned", bad=set(), train_seed=42)
        self.write_run("seed43", "qwen", "fine_tuned", bad=set(range(12)), train_seed=43)
        code, out = self.run_cli()
        self.assertEqual(code, 0)
        row = out["runs"]["qwen/fine_tuned"]
        self.assertEqual((out["n_images"], out["n_cards"], out["n_fields"]), (24, 12, 48))
        self.assertAlmostEqual(row["fa_by_seed"]["42"], 1.0)
        self.assertAlmostEqual(row["fa_by_seed"]["43"], 1 - 12 / 48)
        self.assertAlmostEqual(row["fa_with_side"], 1 - 6 / 72)
        self.assertAlmostEqual(row["whole_side"], 18 / 24)
        self.assertAlmostEqual(row["fa_content"], 1 - 6 / 48)
        self.assertGreater(row["fa_seed_sd"], 0)
        self.assertEqual(row["errors"]["ho_va_ten"], {"unrelated": 6.0})
        self.assertNotIn("fa_no_noi_cap", row)
        self.assertTrue(row["fa_ci"][0] <= row["fa_content"] <= row["fa_ci"][1])
        self.assertTrue(any("seed 44" in g for g in out["gaps"]))

    def test_clear_difference_is_found_and_none_is_not_invented(self):
        for seed in (42, 43, 44):
            self.write_run(f"seed{seed}", "qwen", "fine_tuned", bad=set(), train_seed=seed)
            self.write_run(f"seed{seed}", "internvl", "fine_tuned", bad={seed - 42}, train_seed=seed)
            self.write_run(f"seed{seed}", "qwen", "zero_shot", bad=set(range(self.n)))
        self.write_run("baseline", "paddleocr", "rule_based", bad=set(range(self.n)))
        _, out = self.run_cli()
        between = out["tests"]["Giữa các VLM đã fine-tune"][0]
        self.assertGreaterEqual(between["p_holm"], 0.05)
        zero = out["tests"]["Fine-tuned so với zero-shot"][0]
        self.assertLess(zero["p_holm"], 0.05)
        self.assertEqual((zero["cards_a_better"], zero["cards_b_better"]), (12, 0))
        self.assertEqual(out["runs"]["qwen/zero_shot"]["seeds"], [])
        self.assertIsNone(out["runs"]["qwen/zero_shot"]["fa_seed_sd"])
        self.assertEqual(len(out["tests"]["VLM fine-tuned so với OCR + luật"]), 2)

    def test_runs_that_do_not_belong_are_left_out(self):
        self.write_run("seed42", "qwen", "fine_tuned", bad=set(), train_seed=42)
        self.write_run("seed43", "qwen", "fine_tuned", bad=set(), train_seed=42)
        self.write_run("seed42", "internvl", "fine_tuned", bad=set(), ids=range(20), train_seed=42)
        self.write_run("baseline", "paddleocr", "rule_based", bad=set(), canonicalize=True)
        _, out = self.run_cli()
        self.assertEqual(list(out["runs"]), ["qwen/fine_tuned"])
        self.assertEqual(out["runs"]["qwen/fine_tuned"]["seeds"], [42])
        self.assertEqual(len(out["notes"]), 3)

    def test_wrong_test_file_writes_nothing(self):
        self.write_run("seed42", "qwen", "fine_tuned", bad=set(), train_seed=42)
        self.write_test(range(self.n - 1))
        self.assertEqual(self.run_cli(), (1, None))

    def test_card_shared_with_train_writes_nothing(self):
        path = self.root / "split.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["images"]["cccd_front_900"]["card"] = "card_0003"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        self.write_run("seed42", "qwen", "fine_tuned", bad=set(), train_seed=42)
        self.assertEqual(self.run_cli(), (1, None))

    def test_back_side_is_also_scored_without_the_constant_field(self):
        label = {"dac_diem_nhan_dang": "Sẹo chấm", "ngay_cap": "01/02/2021", "noi_cap": "CỤC A", "mat_the": "sau"}
        golds = {f"cccd_back_{i}": label for i in range(4)}
        preds = {s: {**label, "dac_diem_nhan_dang": "Seo cham"} for s in golds}
        runs = {(m, cmp.FINE_TUNED): {42: {"preds": preds, "report": {"run": {}}}} for m in ("qwen", "internvl")}
        out = cmp.compare(runs, golds, {s: s for s in golds}, 200, 1)
        row = out["runs"]["qwen/fine_tuned"]
        self.assertAlmostEqual(row["fa_content"], 2 / 3)
        self.assertAlmostEqual(row["fa_content_no_marks"], 1.0)
        self.assertAlmostEqual(row["fa_no_noi_cap"], 1 / 2)
        self.assertEqual(row["errors"]["dac_diem_nhan_dang"], {"diacritic": 4.0})
        self.assertEqual(len(out["label_suspects"]), 4)
        text = cmp.to_markdown({**out, "gaps": [], "notes": [], "review": []}, "back")
        self.assertIn("Bỏ thêm `noi_cap`", text)
        self.assertNotIn("Sẹo", text)

    def test_margin_needs_the_whole_interval_inside_it(self):
        for model, bad in (("qwen", set()), ("internvl", {0})):
            self.write_run("seed42", model, "fine_tuned", bad=bad, train_seed=42)
        pair = lambda out: out["tests"]["Giữa các VLM đã fine-tune"][0]
        _, none = self.run_cli()
        self.assertNotIn("a_not_inferior", pair(none))
        self.assertTrue(any("biên" in g for g in none["gaps"]))
        _, wide = self.run_cli("--margin", "20")
        self.assertTrue(pair(wide)["a_not_inferior"] and pair(wide)["b_not_inferior"])
        # internvl is A: behind by one field of 48, and the interval reaches further down.
        _, tight = self.run_cli("--margin", "2")
        self.assertEqual(pair(tight)["a"], "internvl/fine_tuned")
        self.assertFalse(pair(tight)["a_not_inferior"])
        self.assertTrue(pair(tight)["b_not_inferior"])

    def test_accuracy_by_card_generation(self):
        self.write_run("seed42", "qwen", "fine_tuned", bad={0, 1}, train_seed=42)
        images = {f"cccd_front_{i}": "barcode" if i < 4 else "chip" for i in range(self.n - 2)}
        (self.root / "gen.json").write_text(json.dumps({"images": images}), encoding="utf-8")
        _, out = self.run_cli("--generations", str(self.root / "gen.json"))
        found = out["runs"]["qwen/fine_tuned"]["by_generation"]
        self.assertAlmostEqual(found["barcode"]["fa"], 6 / 8)
        self.assertAlmostEqual(found["chip"]["fa"], 1.0)
        self.assertEqual(out["generation_counts"]["barcode"], {"images": 4, "cards": 2})
        self.assertEqual(out["generation_unknown"], 2)

    def test_verdicts_survive_a_new_run_and_values_stay_out_of_the_reports(self):
        self.write_run("seed42", "qwen", "fine_tuned", bad={0, 1}, train_seed=42)
        self.run_cli()
        path = self.root / "out" / "review_front.csv"
        rows = cmp.read_review(path)
        self.assertEqual([(r["image"], r["label"], r["answer"]) for r in rows],
                         [("cccd_front_0", "tên 0", "sai"), ("cccd_front_1", "tên 1", "sai")])
        rows[0]["verdict"] = "nhan_sai"
        cmp.write_review(path, rows)
        self.write_run("seed42", "qwen", "fine_tuned", bad={1}, train_seed=42)  # label of photo 0 corrected
        _, out = self.run_cli()
        self.assertEqual([r["verdict"] for r in cmp.read_review(path)], ["nhan_sai", ""])
        self.assertNotIn("tên 0", json.dumps(out, ensure_ascii=False))
        text = (self.root / "out" / "final_comparison_front.md").read_text(encoding="utf-8")
        self.assertIn("| Nhãn sai, model đúng | 1 |", text)
        self.assertNotIn("tên 0", text.lower())

    def test_other_gpu_and_missing_llm_baseline_are_reported(self):
        self.write_run("seed42", "qwen", "fine_tuned", bad=set(), train_seed=42, environment={"gpu": "L4"})
        self.write_run("baseline", "paddleocr", "rule_based", bad={1}, environment={"gpu": "T4"})
        _, out = self.run_cli()
        self.assertTrue(any("GPU khác nhau" in g for g in out["gaps"]))
        self.assertTrue(any("OCR + LLM" in g for g in out["gaps"]))
        self.write_run("baseline", "paddleocr_llm", "ocr_llm", bad={1}, environment={"gpu": "L4"})
        _, out = self.run_cli()
        self.assertEqual(len(out["tests"]["VLM fine-tuned so với OCR + LLM"]), 1)
        self.assertEqual(len(out["tests"]["OCR + LLM so với OCR + luật"]), 1)

    def test_uneven_epochs_are_reported(self):
        self.write_run("seed42", "qwen", "fine_tuned", bad=set(), train_seed=42, train_epochs=3)
        self.write_run("seed42", "internvl", "fine_tuned", bad=set(), train_seed=42, train_epochs=2)
        _, out = self.run_cli()
        self.assertTrue(any("epoch" in g for g in out["gaps"]))


if __name__ == "__main__":
    unittest.main()
