"""Card generation from printed titles. All text here is made up."""

import json
import tempfile
import unittest
from pathlib import Path

from src.data_pipeline import card_generation as cg

BARCODE = ["CĂN CƯỚC CÔNG DÂN", "Họ và tên:", "Quê quán:", "Nơi thường trú:"]
CHIP = ["CĂN CƯỚC CÔNG DÂN", "Citizen Identity Card", "Họ và tên / Full name:", "Quê quán / Place of origin:"]


def manifest(rows):
    return {"images": {s: {"split": split, "card": card, "origin": origin} for s, split, card, origin in rows}}


class ReadGeneration(unittest.TestCase):
    def test_front(self):
        self.assertEqual(cg.read_generation(BARCODE, "front"), "barcode")
        self.assertEqual(cg.read_generation(CHIP, "front"), "chip")
        self.assertEqual(cg.read_generation(["CĂN CƯỚC", "IDENTITY CARD", "Số định danh cá nhân / Personal "
                                             "identification number"], "front"), "2024")

    def test_too_little_text_is_not_a_barcode_card(self):
        self.assertIsNone(cg.read_generation(["CĂN CƯỚC", "Họ và tên"], "front"))
        self.assertIsNone(cg.read_generation(BARCODE + ["Full name"], "front"))
        self.assertIsNone(cg.read_generation([], "back"))

    def test_back(self):
        self.assertEqual(cg.read_generation(["Đặc điểm nhận dạng", "IDVNM0010000001"], "back"), "chip")
        self.assertEqual(cg.read_generation(["Nơi cư trú / Place of residence", "BỘ CÔNG AN", "IDVNM"], "back"), "2024")
        self.assertEqual(cg.read_generation(["Đặc điểm nhận dạng", "Ngón trỏ trái"], "back"), "barcode")


class Decide(unittest.TestCase):
    rows = [("cccd_front_1", "train", "a", "real"), ("cccd_front_2", "train", "a", "real"),
            ("cccd_front_3", "test", "b", "real"), ("cccd_front_4", "test", "c", "real"),
            ("cccd_front_5", "test", "c", "real"), ("cccd_front_9", "train", "s", "synthetic")]

    def test_photos_of_one_card_help_each_other(self):
        texts = {"cccd_front_1": CHIP, "cccd_front_3": ["mờ"], "cccd_front_4": CHIP, "cccd_front_5": BARCODE,
                 "cccd_front_9": CHIP}
        out = cg.decide(manifest(self.rows), texts)
        self.assertEqual(out["images"], {"cccd_front_1": "chip", "cccd_front_2": "chip",
                                         "cccd_front_4": "chip", "cccd_front_5": "barcode"})
        self.assertEqual(out["unresolved"], ["cccd_front_3"])
        self.assertEqual(out["mixed_cards"], {"c": ["cccd_front_4", "cccd_front_5"]})
        self.assertEqual(out["summary"]["front"]["train"], {"chip": {"images": 2, "cards": 1}})
        self.assertEqual(out["summary"]["front"]["test"]["unknown"], {"images": 1, "cards": 1})
        self.assertIn("| front | train | - | 2 / 1 | - | - |", cg.to_markdown(out["summary"]))

    def test_a_person_has_the_last_word(self):
        out = cg.decide(manifest(self.rows), {"cccd_front_3": CHIP}, {"cccd_front_3": "barcode"})
        self.assertEqual(out["images"]["cccd_front_3"], "barcode")
        for bad in ({"cccd_front_3": "moi"}, {"cccd_front_9": "chip"}):
            with self.assertRaises(ValueError):
                cg.decide(manifest(self.rows), {}, bad)

    def test_one_photo_per_card_is_read(self):
        self.assertEqual(cg.photos_to_read(manifest(self.rows), "front", {"cccd_front_2", "cccd_front_9"}),
                         ["cccd_front_3", "cccd_front_4"])
        self.assertEqual(cg.photos_to_read(manifest(self.rows), "back", set()), [])

    def test_reading_continues_where_it_stopped(self):
        from types import SimpleNamespace
        from unittest import mock

        from PIL import Image

        from src.baselines.ocr_engines import OcrLine

        read = []

        def engine_that_dies_after(n):
            def read_photo(image):
                if len(read) == n:
                    raise KeyboardInterrupt
                read.append(image.size)
                return [OcrLine(text=t, box=(0, 0, 9, 9)) for t in CHIP]
            return SimpleNamespace(read=read_photo)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "split.json").write_text(json.dumps(manifest(self.rows)), encoding="utf-8")
            (root / "Front").mkdir()
            for i in range(1, 6):
                Image.new("RGB", (8, 8)).save(root / "Front" / f"cccd_front_{i}.png")
            args = ["ocr", "--manifest", str(root / "split.json"), "--side", "front", "--image_root",
                    str(root / "Front"), "--out", str(root / "gen" / "front_ocr.jsonl")]
            target = "src.baselines.ocr_registry.build_engine"
            with mock.patch(target, lambda *a, **k: engine_that_dies_after(2)), self.assertRaises(KeyboardInterrupt):
                cg.main(args)
            with mock.patch(target, lambda *a, **k: engine_that_dies_after(99)):
                self.assertEqual(cg.main(args), 0)
            self.assertEqual(len(read), 3)  # cards a, b, c, one photo each
            texts = cg.read_caches([root / "gen" / "front_ocr.jsonl"])
            self.assertEqual(sorted(texts), ["cccd_front_1", "cccd_front_3", "cccd_front_4"])

    def test_make_writes_names_but_no_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "split.json").write_text(json.dumps(manifest(self.rows)), encoding="utf-8")
            (root / "a_ocr.jsonl").write_text(json.dumps(
                {"image": "x/cccd_front_1.png", "lines": [{"text": t} for t in CHIP]}) + "\n", encoding="utf-8")
            self.assertEqual(cg.main(["make", "--manifest", str(root / "split.json"), "--ocr",
                                      str(root / "a_ocr.jsonl"), "--out", str(root / "gen.json")]), 0)
            text = (root / "gen.json").read_text(encoding="utf-8")
            self.assertNotIn("Full name", text)
            self.assertEqual(json.loads(text)["images"]["cccd_front_2"], "chip")


if __name__ == "__main__":
    unittest.main()
