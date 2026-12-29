"""Classification of wrong fields. All identities here are made up."""

import unittest

from src.utils.error_analysis import (
    ERROR_KINDS, classify, count_errors, label_suspects, strip_marks, without_marks,
)
from src.utils.metrics import evaluate

GOLD = {
    "so_cccd": "001090000001", "ho_va_ten": "TRẦN THỊ HOÀ", "ngay_sinh": "02/01/1990",
    "que_quan": "Xã Tân Khang, Huyện Lấp Vò", "noi_thuong_tru": "Thôn 8, Xã Mỹ Đức, Tỉnh An Giang",
    "co_gia_tri_den": None, "mat_the": "truoc",
}


def kind(key, value, gold=GOLD):
    return classify({**gold, key: value}, gold, key)


class Classify(unittest.TestCase):
    def test_correct_after_normalisation(self):
        self.assertIsNone(kind("ho_va_ten", " trần  thị hoà"))
        self.assertIsNone(kind("co_gia_tri_den", "null"))

    def test_nothing_to_read(self):
        self.assertEqual(classify({}, GOLD, "ho_va_ten"), "unparsed")
        self.assertIsNone(classify({}, GOLD, "co_gia_tri_den"))
        self.assertEqual(kind("ho_va_ten", None), "missing")
        self.assertEqual(classify({"so_cccd": "1"}, GOLD, "ho_va_ten"), "missing")
        self.assertEqual(kind("co_gia_tri_den", "02/01/2030"), "invented")

    def test_format_only(self):
        self.assertEqual(kind("que_quan", "Xã Tân Khang - Huyện Lấp Vò."), "format")
        self.assertEqual(kind("ho_va_ten", "TRẦN THỊ HÒA"), "format")
        self.assertEqual(kind("ngay_sinh", "2-1-1990"), "format")

    def test_diacritic(self):
        self.assertEqual(kind("ho_va_ten", "TRẦN THI HOÀ"), "diacritic")
        self.assertEqual(kind("que_quan", "Xã Tấn Khang Huyện Lập Vò"), "diacritic")
        self.assertEqual(kind("noi_thuong_tru", "Thôn 8, Xã Mỹ Dức, Tỉnh An Giang"), "diacritic")

    def test_boundary(self):
        self.assertEqual(kind("noi_thuong_tru", "Xã Mỹ Đức, Tỉnh An Giang"), "boundary")
        self.assertEqual(kind("que_quan", "Quê quán: Xã Tân Khang, Huyện Lấp Vò"), "boundary")

    def test_copy_of_another_field(self):
        self.assertEqual(kind("que_quan", "Thôn 8, Xã Mỹ Đức"), "other_field")
        self.assertEqual(kind("ngay_sinh", "001090000001"), "other_field")

    def test_an_ending_shared_by_two_addresses_is_not_a_copy(self):
        gold = {**GOLD, "que_quan": "Xã Mỹ Đức, Tỉnh An Giang"}
        self.assertEqual(kind("noi_thuong_tru", "Thôn 6, Xã Mỹ Đức, Tỉnh An Giang", gold), "digit")

    def test_digit(self):
        self.assertEqual(kind("so_cccd", "001090000007"), "digit")
        self.assertEqual(kind("so_cccd", "00109000001"), "digit")
        self.assertEqual(kind("noi_thuong_tru", "Thôn 6, Xã Mỹ Đức, Tỉnh An Giang"), "digit")

    def test_words(self):
        self.assertEqual(kind("ho_va_ten", "TRẦN THỊ HOA MAI"), "boundary")
        self.assertEqual(kind("ho_va_ten", "TRẦN THẾ HOÀNG"), "misread")
        self.assertEqual(kind("ho_va_ten", "LÊ QUỐC VƯỢNG"), "unrelated")

    def test_word_missing_in_the_middle_is_not_a_boundary(self):
        self.assertEqual(kind("ho_va_ten", "TRẦN HOÀ"), "misread")


class Counts(unittest.TestCase):
    def test_every_wrong_field_is_counted_once_and_agrees_with_the_score(self):
        golds = {"a": GOLD, "b": GOLD, "c": GOLD}
        preds = {"a": {**GOLD, "ho_va_ten": "TRAN THI HOA", "que_quan": None}, "b": {}, "c": GOLD}
        counts = count_errors(preds, golds)
        self.assertNotIn("mat_the", counts)
        wrong = sum(n for c in counts.values() for k, n in c.items() if k != "ok")
        content = lambda r: {k: v for k, v in r.items() if k != "mat_the"}
        fa = evaluate([content(preds[s]) for s in golds], [content(g) for g in golds.values()])
        self.assertEqual(wrong, round((1 - fa.field_accuracy) * fa.n_fields))
        self.assertEqual(wrong, 2 + 5)
        self.assertLessEqual({k for c in counts.values() for k in c}, {*ERROR_KINDS, "ok"})

    def test_score_without_marks(self):
        pred = without_marks({"ho_va_ten": "Tran Thi Hoa", "mat_the": None})
        self.assertEqual(pred["ho_va_ten"], without_marks(GOLD)["ho_va_ten"])
        self.assertEqual(strip_marks("Đặng Ữ"), "Dang U")


class LabelSuspects(unittest.TestCase):
    def test_only_a_shared_answer_against_the_label(self):
        golds = {"a": GOLD, "b": GOLD, "c": GOLD}
        same = {"a": {**GOLD, "ho_va_ten": "LÊ A"}, "b": {**GOLD, "ho_va_ten": "LÊ B"}, "c": GOLD}
        other = {"a": {**GOLD, "ho_va_ten": "LÊ  A"}, "b": {**GOLD, "ho_va_ten": "LÊ C"}, "c": {}}
        found = label_suspects({"qwen": [same, same, golds], "internvl": [other]}, golds)
        self.assertEqual(found, [{"image": "a", "field": "ho_va_ten"}])

    def test_unparsed_answers_and_a_single_backbone_say_nothing(self):
        golds = {"a": GOLD}
        blank = {"a": {**GOLD, "ho_va_ten": None}}
        self.assertEqual(label_suspects({"qwen": [blank], "internvl": [blank]}, golds),
                         [{"image": "a", "field": "ho_va_ten"}])
        self.assertEqual(label_suspects({"qwen": [{"a": {}}], "internvl": [{"a": {}}]}, golds), [])
        self.assertEqual(label_suspects({"qwen": [{"a": {**GOLD, "ho_va_ten": "X"}}]}, golds), [])


if __name__ == "__main__":
    unittest.main()
