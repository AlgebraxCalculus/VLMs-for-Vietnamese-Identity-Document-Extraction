"""Second pass over suspicious front labels. All identities here are made up."""

import json
import tempfile
import unittest
from pathlib import Path

try:
    from src.data_pipeline.label_tool import LabelStore
except ImportError:
    LabelStore = None

from src.data_pipeline.label_report import build_report, kappa
from tests.test_card_split import back, front, number, record


def write(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def gold(rec):
    return json.loads(rec["conversations"][1]["value"])


def save(store, stem, note=None, **values):
    idx = next(i for i in range(store.count()) if Path(store.record(i)["image"]).stem == stem)
    store.update_record(idx, {**store.get_fields(idx)[1], **values}, note)
    store.save_all()


@unittest.skipIf(LabelStore is None, "cần gradio")
class SuspectQueue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "Front_draft.jsonl"
        self.write([
            front(1, number(1), noi_thuong_tru="Phố <A>"),
            front(2, number(2), name="Trần Văn B"),          # nothing wrong
            front(3, number(3)[:11], name="Lê Văn C"),       # 11 digits
            front(4, number(1), noi_thuong_tru="Phố B"),     # same card as 1
        ])

    def write(self, records):
        self.path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")

    def open(self, **kw):
        return LabelStore(self.path, Path("."), mode="suspect", **kw)

    @staticmethod
    def names(store):
        return [Path(store.record(i)["image"]).stem for i in range(store.count())]

    def fix(self, store, idx, **values):
        fields = store.get_fields(idx)[1]
        store.update_record(idx, {**fields, **values})
        store.save_all()

    def test_only_suspects_grouped_by_card(self):
        store = self.open()
        self.assertEqual(self.names(store), ["cccd_front_1", "cccd_front_4", "cccd_front_3"])
        self.assertIn("Thẻ 1/2, ảnh 2/2", store.get_fields(1)[2])
        self.assertEqual(store.num_reviewed(), 0)

    def test_reason_is_shown_and_escaped(self):
        store = self.open()
        self.assertIn("Phố &lt;A&gt; — 1 ảnh ← <b>ảnh này</b>", store.explain(0))
        self.assertIn("Phố B — 1 ảnh</li>", store.explain(0))
        self.assertIn("12 chữ số", store.explain(2))

    def test_opening_changes_nothing_and_first_save_keeps_a_backup(self):
        before = self.path.read_bytes()
        store = self.open()
        self.assertEqual(self.path.read_bytes(), before)
        self.fix(store, 0, noi_thuong_tru="Phố B")
        self.fix(store, 1)
        self.assertEqual((self.path.parent / "Front_draft.jsonl.bak_recheck").read_bytes(), before)

    def test_next_session_resumes_even_when_the_conflict_is_gone(self):
        self.fix(self.open(), 0, noi_thuong_tru="Phố B")
        store = self.open()
        self.assertEqual(self.names(store), ["cccd_front_1", "cccd_front_4", "cccd_front_3"])
        self.assertEqual(self.names(store)[store.next_needing(-1)], "cccd_front_4")
        self.assertIn("đã khớp", store.explain(1))
        self.assertEqual(store.num_unresolved(), 1)

    def test_records_outside_the_queue_are_saved_untouched(self):
        store = self.open()
        self.fix(store, 2, so_cccd=number(3))
        saved = [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(saved), 4)
        self.assertEqual(saved[1], front(2, number(2), name="Trần Văn B"))
        self.assertEqual(json.loads(saved[2]["conversations"][1]["value"])["so_cccd"], number(3))

    def test_back_labels_are_refused(self):
        self.write([back(1)])
        with self.assertRaises(ValueError):
            self.open()

    def test_normal_mode_still_walks_every_record(self):
        store = LabelStore(self.path, Path("."))
        self.assertEqual((store.count(), store.num_reviewed()), (4, 4))
        self.assertIsNone(store.next_needing(0))

    def test_an_image_listed_twice_keeps_one_label(self):
        self.write([front(1, number(1), noi_thuong_tru="A"), front(1, number(1), noi_thuong_tru="A"),
                    front(2, number(1), noi_thuong_tru="B")])
        self.fix(self.open(), 0, noi_thuong_tru="B")
        self.assertEqual([gold(r)["noi_thuong_tru"] for r in read(self.path)], ["B", "B", "B"])


@unittest.skipIf(LabelStore is None, "cần gradio")
class BackPass(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "Back_draft.jsonl"
        labels = {"dac_diem_nhan_dang": None, "ngay_cap": "01/01/2021", "noi_cap": "CỤC TRƯỞNG"}
        write(self.path, [record(f"/x/cccd_back_{i}.png", labels) for i in range(1, 31)])
        self.provenance = self.root / "provenance_back.json"
        self.provenance.write_text(json.dumps(
            {"nhan": {f"cccd_back_{i}": "real" if i <= 12 else "synth" for i in range(1, 31)}}))

    def open(self, **kw):
        return LabelStore(self.path, Path("."), mode="back", provenance=self.provenance,
                          synth_sample=5, **kw)

    def test_all_real_photos_in_order_then_a_fixed_synthetic_sample(self):
        names = [Path(self.open().record(i)["image"]).stem for i in range(17)]
        self.assertEqual(names[:12], [f"cccd_back_{i}" for i in range(1, 13)])
        self.assertEqual((self.open().count(), self.open().num_reviewed()), (17, 0))
        self.assertEqual(names, [Path(self.open().record(i)["image"]).stem for i in range(17)])

    def test_label_from_before_the_overwrite_is_shown(self):
        old = read(self.path)
        old[0]["conversations"][1]["value"] = json.dumps({"noi_cap": "BỘ <CÔNG AN>"}, ensure_ascii=False)
        write(self.root / "Back_draft.jsonl.bak_noicap", old)
        store = self.open()
        self.assertIn("BỘ &lt;CÔNG AN&gt;", store.explain(0))
        self.assertIn("đọc lại trên ảnh", store.explain(1))

    def test_report_keeps_real_and_synthetic_apart(self):
        store = self.open()
        save(store, "cccd_back_1", noi_cap="BỘ CÔNG AN")
        save(store, "cccd_back_2", noi_cap="CUC TRUONG")
        save(store, Path(store.record(12)["image"]).stem)
        text = build_report(self.path)
        self.assertIn("**Ảnh chụp thẻ thật:** đã duyệt 2/12 ảnh.", text)
        self.assertIn("| `noi_cap` | 2/2 (100.0%) | 1 |", text)
        self.assertIn("**Mẫu ngẫu nhiên ảnh tổng hợp:** đã duyệt 1/5 ảnh.", text)
        self.assertNotIn("CÔNG AN", text)
        self.assertEqual(self.open().num_reviewed(), 3)

    def test_front_fields_are_not_added(self):
        save(self.open(), "cccd_back_1")
        self.assertEqual(set(gold(read(self.path)[0])), {"dac_diem_nhan_dang", "ngay_cap", "noi_cap", "mat_the"})

    def test_provenance_is_required(self):
        with self.assertRaises(ValueError):
            LabelStore(self.path, Path("."), mode="back")


@unittest.skipIf(LabelStore is None, "cần gradio")
class TwoAnnotators(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "Front_draft.jsonl"
        self.second = self.path.with_name("Front_second.jsonl")
        self.manifest = Path(tmp.name) / "card_split.json"
        write(self.path, [front(i, number(i), name=f"NGƯỜI SỐ {i}", noi_thuong_tru="Phố Huế")
                          for i in range(1, 6)])
        self.split = {f"cccd_front_{i}": {"split": "train" if i == 5 else "test", "card": f"card_{i}",
                                          "origin": "real"} for i in range(1, 6)}
        self.manifest.write_text(json.dumps({"images": self.split}))

    def open(self, mode):
        return LabelStore(self.path, Path("."), mode=mode, split_manifest=self.manifest)

    def annotate(self, i, **extra):
        save(self.open("second"), f"cccd_front_{i}", **{**gold(front(
            i, number(i), name=f"Người số {i}", noi_thuong_tru="Phố Huế")), **extra})

    def report(self):
        return build_report(self.path, {"images": self.split})

    def test_second_annotator_sees_no_label_and_leaves_the_draft_alone(self):
        before = self.path.read_bytes()
        store = self.open("second")
        self.assertEqual(store.count(), 4)
        for i in range(4):
            self.assertEqual({k: v for k, v in store.get_fields(i)[1].items() if v}, {"mat_the": "truoc"})
        self.annotate(2)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertNotIn("NGƯỜI SỐ", self.second.read_text(encoding="utf-8"))
        self.assertEqual((self.open("second").count(), self.open("second").num_reviewed()), (4, 1))

    def test_empty_answer_needs_a_note(self):
        store = self.open("second")
        with self.assertRaises(ValueError):
            store.update_record(0, store.get_fields(0)[1], "")
        store.update_record(0, store.get_fields(0)[1], "ảnh mờ")
        self.assertEqual((store.num_reviewed(), store.note(0)), (1, "ảnh mờ"))

    def test_settling_opens_only_real_differences_and_keeps_the_agreement(self):
        self.annotate(1)                                    # differs in letter case only
        self.annotate(2, noi_thuong_tru="Phố Huê")
        self.annotate(3, ngay_sinh="02/02/1990")
        text = self.report()
        self.assertIn("3/4 ảnh test", text)
        self.assertIn("| `noi_thuong_tru` | 2/3 (66.7%) | 3/3 (100.0%) |", text)
        self.assertIn("Đã chốt 0/2 ảnh.", text)

        store = self.open("settle")
        self.assertEqual(store.count(), 2)
        self.assertIn("Người 2: Phố Huê", store.explain(0))
        save(store, "cccd_front_2", noi_thuong_tru="Phố Huê")
        after = self.report()
        self.assertIn("| `noi_thuong_tru` | 2/3 (66.7%) | 3/3 (100.0%) |", after)
        self.assertIn("| `noi_thuong_tru` | 0 | 1 | 0 | 0 |", after)
        self.assertIn("Đã chốt 1/2 ảnh.", after)
        self.assertNotIn("Phố", after)

        again = self.open("settle")
        self.assertEqual((again.count(), again.num_reviewed()), (2, 1))
        self.assertIn("Người 1: Phố Huế", again.explain(0))

    def test_a_corrected_number_that_joins_two_splits_is_reported(self):
        self.assertIn("Không có thẻ nào nằm ở hai tập.", self.report())
        self.annotate(1, so_cccd=number(5))
        save(self.open("settle"), "cccd_front_1", so_cccd=number(5))
        self.assertIn("- cccd_front_1, cccd_front_5", self.report())

    def test_a_split_and_a_second_file_are_required(self):
        with self.assertRaises(ValueError):
            LabelStore(self.path, Path("."), mode="second")
        with self.assertRaises(ValueError):
            self.open("settle")

    def test_kappa(self):
        self.assertIsNone(kappa(["a", "a"], ["a", "a"]))
        self.assertAlmostEqual(kappa(["a", "a", "b", "b"], ["a", "b", "b", "b"]), 0.5)


if __name__ == "__main__":
    unittest.main()
