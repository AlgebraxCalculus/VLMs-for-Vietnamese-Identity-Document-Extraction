"""Card-level split. All identities here are made up."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

from src.data_pipeline import card_split as cs
from src.data_pipeline import prepare_dataset
from src.models.vlm_registry import preprocess_image


def front(i, number, name="Nguyễn Văn A", born="01/02/1990", **extra):
    gold = {"so_cccd": number, "ho_va_ten": name, "ngay_sinh": born,
            "que_quan": "X", "noi_thuong_tru": "Y", "co_gia_tri_den": "01/02/2030", **extra}
    return record(f"/content/Front/cccd_front_{i}.png", gold)


def back(i):
    return record(f"/content/Back/cccd_back_{i}.png", {"ngay_cap": "01/01/2021"})


def record(image, gold):
    return {"image": image, "_meta": {"reviewed": True},
            "conversations": [{"value": "<image>"}, {"value": json.dumps(gold, ensure_ascii=False)}]}


def number(i):
    return f"0010900{i:05d}"


def mrz(num):
    return f"IDVNM{num[3:]}5{num}<<7"


class Keys(unittest.TestCase):
    def test_typo_in_number_still_links_photos_of_one_card(self):
        keys = {"a": cs.front_keys({"so_cccd": number(1), "ho_va_ten": "Lê Đức B", "ngay_sinh": "03/04/1988"}),
                "b": cs.front_keys({"so_cccd": number(2), "ho_va_ten": "LÊ ĐỨC  B", "ngay_sinh": "03/04/1988"}),
                "c": cs.front_keys({"so_cccd": number(3), "ho_va_ten": "Lê Đức B", "ngay_sinh": "05/04/1988"})}
        self.assertEqual(cs.group_by_card(keys), [["a", "b"], ["c"]])

    def test_mrz_must_confirm_itself(self):
        good = mrz(number(7))
        self.assertEqual(cs.mrz_card_number([good]), number(7))
        self.assertIsNone(cs.mrz_card_number([good.replace("IDVNM0", "IDVNM1")]))
        self.assertIsNone(cs.mrz_card_number([good, mrz(number(8))]))

    def test_augmented_copy_maps_to_its_original(self):
        self.assertEqual(cs.image_stem(r"C:\aug\cccd_front_12_aug1.png"), "cccd_front_12")


class BackNumbers(unittest.TestCase):
    def test_numbers_follow_file_name_order(self):
        names = [f"cccd_back_{number(i)}.jpg" for i in (3, 1, 2)]
        self.assertEqual(cs.card_numbers_from_names(names),
                         {"cccd_back_1": number(1), "cccd_back_2": number(2), "cccd_back_3": number(3)})

    def test_unnumbered_file_would_shift_the_order(self):
        with self.assertRaises(cs.SplitError):
            cs.card_numbers_from_names([f"cccd_back_{number(1)}.jpg", "scan.jpg"])

    def test_ocr_must_confirm_the_order(self):
        named = {f"cccd_back_{i}": number(i) for i in range(1, 31)}
        ocr = dict(list(named.items())[:20])
        self.assertEqual(cs.merge_back_numbers(named, ocr), named)
        with self.assertRaises(cs.SplitError):
            cs.merge_back_numbers(named, {**ocr, "cccd_back_5": number(6)})
        with self.assertRaises(cs.SplitError):
            cs.merge_back_numbers(named, {"cccd_back_1": number(1)})


class Manifest(unittest.TestCase):
    def setUp(self):
        self.front = [front(i, number(i // 3), name=f"Người {i // 3}") for i in range(300)]
        self.back = [back(i) for i in range(1, 121)]
        self.numbers = {f"cccd_back_{i}": number(500 + i) for i in range(1, 61)}
        self.synthetic = {f"cccd_back_{i}" for i in range(61, 121)}

    def build(self, seed=42, **kw):
        return cs.build_manifest(self.front, self.back, self.numbers, self.synthetic,
                                 (0.7, 0.1, 0.2), seed, **kw)

    def test_no_card_in_two_splits_and_ratios_hold(self):
        m = self.build()
        splits = {}
        for v in m["images"].values():
            splits.setdefault(v["card"], set()).add(v["split"])
        self.assertTrue(all(len(s) == 1 for s in splits.values()))
        self.assertAlmostEqual(m["summary"]["front"]["test"]["images"] / 300, 0.2, delta=0.02)
        self.assertEqual(m["summary"]["back"]["test"]["real_images"], 12)

    def test_synthetic_only_in_train(self):
        m = self.build()
        self.assertEqual({v["split"] for v in m["images"].values() if v["origin"] == "synthetic"}, {"train"})

    def test_two_sides_of_one_card_stay_together(self):
        self.numbers["cccd_back_1"] = number(0)
        for seed in range(5):
            images = self.build(seed)["images"]
            self.assertEqual(images["cccd_back_1"]["split"], images["cccd_front_0"]["split"])

    def test_same_seed_same_split_and_no_number_leaks(self):
        a, b = self.build(), self.build()
        self.assertEqual(a, b)
        self.assertNotIn(number(1), json.dumps(a))

    def test_unidentified_real_card_stops_the_split(self):
        del self.numbers["cccd_back_9"]
        with self.assertRaises(cs.UnresolvedCards) as ctx:
            self.build()
        self.assertEqual(ctx.exception.stems, ["cccd_back_9"])
        self.assertEqual(self.build(drop_unresolved=True)["dropped"], ["cccd_back_9"])
        self.assertIn("cccd_back_9", self.build(overrides={"cccd_back_9": number(900)})["images"])

    def test_audit_finds_the_leak_of_an_image_level_split(self):
        m = self.build()
        clean = {n: {s for s, v in m["images"].items() if v["split"] == n} for n in cs.SPLITS}
        self.assertEqual(cs.audit(clean, m)["n_test_seen_in_train"], 0)
        leaked = {"train": {"cccd_front_0"}, "val": set(), "test": {"cccd_front_1", "cccd_front_30"}}
        report = cs.audit(leaked, m)
        self.assertEqual((report["seen"], report["unseen"]), (["cccd_front_1"], ["cccd_front_30"]))

    def test_records_missing_from_manifest_are_an_error(self):
        with self.assertRaises(cs.SplitError):
            cs.split_by_manifest([front(999, number(999))], self.build())


class Records(unittest.TestCase):
    def test_repeated_record_is_dropped_but_conflict_is_an_error(self):
        a = front(1, number(1))
        self.assertEqual(len(cs.unique_records([a, front(1, number(1))])), 1)
        with self.assertRaises(cs.SplitError):
            cs.unique_records([a, front(1, number(2))])

    def test_label_issues_give_codes_without_values(self):
        issues = cs.label_issues([
            front(1, number(1)[1:], name="A"), front(2, number(2), name="B", born="01/01/1975"),
            front(3, number(3), name="C"), front(4, number(3), name="C", que_quan="Z")])
        self.assertEqual(issues, {
            "cccd_front_1": ["so_cccd_khong_du_12_so"], "cccd_front_2": ["so_cccd_lech_nam_sinh"],
            "cccd_front_3": ["que_quan_khac_anh_cung_the"], "cccd_front_4": ["que_quan_khac_anh_cung_the"]})

    def test_template_front(self):
        self.assertTrue(cs.is_template_front({"que_quan": None, "noi_thuong_tru": "null"}))
        self.assertFalse(cs.is_template_front({"que_quan": "X"}))

    def test_photograph_among_template_images_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for i in range(4):
                img = Image.new("RGB", (660, 443), (200, 230, 225))
                ImageDraw.Draw(img).text((210, 300), f"NGUOI {i}", fill="black")
                if i == 3:
                    ImageDraw.Draw(img).rectangle((0, 0, 400, 170), fill=(40, 30, 20))
                paths[f"cccd_front_{i}"] = Path(tmp) / f"{i}.png"
                img.save(paths[f"cccd_front_{i}"])
            self.assertEqual(cs.template_outliers(paths), ["cccd_front_3"])


class BackRatios(unittest.TestCase):
    def test_only_back_cards_follow_them(self):
        front_recs = [front(i, number(i), name=f"Người {i}") for i in range(200)]
        back_recs = [back(i) for i in range(1000, 1200)]
        numbers = {f"cccd_back_{i}": number(i) for i in range(1000, 1200)}
        made = [cs.build_manifest(front_recs, back_recs, numbers, set(), (0.7, 0.1, 0.2), 42, back_ratios=r)
                for r in (None, (0.5, 0.1, 0.4))]
        count = lambda m, side: [m["summary"][side][s]["real_images"] for s in cs.SPLITS]
        self.assertEqual([count(m, "front") for m in made], [[140, 20, 40]] * 2)
        self.assertEqual([count(m, "back") for m in made], [[140, 20, 40], [100, 20, 80]])
        self.assertEqual(made[1]["back_ratios"], [0.5, 0.1, 0.4])
        with self.assertRaises(cs.SplitError):
            cs.build_manifest(front_recs, back_recs, numbers, set(), (0.7, 0.1, 0.2), 42,
                              back_ratios=(0.5, 0.1, 0.5))


class PrepareFromAnotherAccount(unittest.TestCase):
    """The draft names images by the absolute path of the account that labelled them."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        recs = [record(f"/content/drive/MyDrive/cccd_project/Data/Front/cccd_front_{i}.png",
                       {"so_cccd": number(i)}) for i in range(1, 4)]
        (self.root / "draft.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        (self.root / "split.json").write_text(json.dumps({"images": {
            f"cccd_front_{i}": {"split": s, "card": f"card_{i}", "origin": "real"}
            for i, s in enumerate(cs.SPLITS, 1)}}))
        (self.root / "Front").mkdir()
        for i in range(1, 4):
            Image.new("RGB", (8, 8)).save(self.root / "Front" / f"cccd_front_{i}.png")

    def prepare(self, image_root):
        argv = ["prepare_dataset", "--input", str(self.root / "draft.jsonl"),
                "--out_dir", str(self.root / "out"), "--aug_dir", str(self.root / "aug"),
                "--split_manifest", str(self.root / "split.json"), "--image_root", str(image_root)]
        with mock.patch("sys.argv", argv):
            prepare_dataset.main()

    def test_images_are_found_by_name(self):
        self.prepare(self.root / "Front")
        read = lambda s: [r["image"] for r in cs.load_jsonl(self.root / "out" / f"{s}.jsonl")]
        self.assertEqual(read("test"), ["cccd_front_3.png"])
        self.assertEqual([Path(p).name for p in read("train")],
                         ["cccd_front_1.png", "cccd_front_1_aug0.png", "cccd_front_1_aug1.png"])

    def test_augmented_copy_gives_training_the_same_pixels_as_a_full_size_one(self):
        src = self.root / "Front" / "cccd_front_1.png"
        Image.effect_noise((1500, 940), 60).convert("RGB").save(src)
        self.prepare(self.root / "Front")
        rng = random.Random(42)
        base = Image.open(src).convert("RGB")
        for i in range(2):
            full = preprocess_image(prepare_dataset.augment_image(base, rng))
            saved = Image.open(self.root / "aug" / f"cccd_front_1_aug{i}.png")
            self.assertEqual(max(saved.size), 1024)
            loaded = preprocess_image(saved.convert("RGB"))
            self.assertEqual((loaded.size, loaded.tobytes()), (full.size, full.tobytes()))

    def test_a_wrong_folder_stops_instead_of_dropping_the_augmentation(self):
        with self.assertRaises(SystemExit):
            self.prepare(self.root)
        self.assertFalse((self.root / "out" / "train.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
