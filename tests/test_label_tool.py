"""Second pass over suspicious front labels. All identities here are made up."""

import json
import tempfile
import unittest
from pathlib import Path

try:
    from src.data_pipeline.label_tool import LabelStore
except ImportError:
    LabelStore = None

from tests.test_card_split import back, front, number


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
        return LabelStore(self.path, Path("."), suspect_only=True, **kw)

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


if __name__ == "__main__":
    unittest.main()
