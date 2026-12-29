"""What kind of error is each wrong field?

Every wrong field gets exactly one kind, the first that applies, from the most to the least
specific. The rules see only the prediction and the label, never the photo. So they cannot
tell a wrong label from a wrong answer, nor an invented value from a badly misread one:
`unrelated` marks candidates for hallucination, `label_suspects` marks candidates for a
wrong label, and a person has to look at both.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from src.utils.cccd_schema import SIDE_FIELD
from src.utils.metrics import levenshtein, normalize_text

# Order of precedence, and of the rows in every table.
ERROR_KINDS: Dict[str, str] = {
    "unparsed": "Không đọc được JSON",
    "missing": "Bỏ trống dù nhãn có giá trị",
    "invented": "Điền giá trị dù nhãn trống",
    "format": "Chỉ khác dấu câu, khoảng trắng, vị trí dấu thanh",
    "diacritic": "Chỉ sai dấu tiếng Việt",
    "boundary": "Thiếu hoặc thừa chữ ở đầu/cuối trường",
    "other_field": "Chép giá trị của trường khác",
    "digit": "Chỉ sai chữ số",
    "misread": "Sai một phần chữ",
    "unrelated": "Khác hẳn nhãn (nghi bịa)",
}

_TONES = {"\u0300", "\u0301", "\u0303", "\u0309", "\u0323"}  # huyen, sac, nga, hoi, nang
_MIN_COPY = 4  # shorter values match by chance
_RELATED = 0.5  # share of characters in common below which a value counts as unrelated


def strip_marks(text: str) -> str:
    """Remove tone and vowel marks. `đ` has no decomposition, so it is mapped by hand."""
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in text if not unicodedata.combining(c))


def _words(text: str) -> List[str]:
    return re.findall(r"\w+", text)


def _free_tones(word: str) -> Tuple[str, Tuple[str, ...]]:
    """The word without its tones, and the tones apart: `hoà` and `hòa` come out equal."""
    parts = unicodedata.normalize("NFD", word)
    letters = "".join(c for c in parts if c not in _TONES)
    return letters, tuple(sorted(c for c in parts if c in _TONES))


def _spelling(text: str) -> Tuple[str, Tuple[str, ...]]:
    """Letters, digits and marks only: no punctuation, spacing, or tone position."""
    if re.fullmatch(r"\d{1,2}\D\d{1,2}\D\d{4}", text):
        return "".join(f"{int(n):02d}" for n in _words(text)), ()
    words = [_free_tones(w) for w in _words(text)]
    return "".join(w for w, _ in words), tuple(t for _, tones in words for t in tones)


def _inside(short: Sequence[str], long: Sequence[str]) -> bool:
    n = len(short)
    return 0 < n < len(long) and any(list(long[i:i + n]) == list(short) for i in range(len(long) - n + 1))


def classify(pred: dict, gold: dict, key: str) -> Optional[str]:
    """Kind of error of one field, or None when it is correct."""
    p, g = normalize_text((pred or {}).get(key)), normalize_text(gold.get(key))
    if p == g:
        return None
    if not pred:
        return "unparsed"
    if not p:
        return "missing"
    if not g:
        return "invented"
    if _spelling(p) == _spelling(g):
        return "format"

    plain_p, plain_g = _words(strip_marks(p)), _words(strip_marks(g))
    joined_p, joined_g = "".join(plain_p), "".join(plain_g)
    if joined_p == joined_g:
        return "diacritic"
    if _inside(plain_p, plain_g) or _inside(plain_g, plain_p):
        return "boundary"
    for other, value in gold.items():
        if other in (key, SIDE_FIELD):
            continue
        source = "".join(_words(strip_marks(normalize_text(value))))
        # Two addresses of one card often share their ending: that part is not a copy.
        copied = joined_p in source or (source in joined_p and source not in joined_g)
        if min(len(source), len(joined_p)) >= _MIN_COPY and copied:
            return "other_field"
    if re.sub(r"\d", "#", joined_p) == re.sub(r"\d", "#", joined_g) or (joined_p + joined_g).isdigit():
        return "digit"
    longest = max(len(joined_p), len(joined_g))
    return "misread" if 1 - levenshtein(joined_p, joined_g) / longest >= _RELATED else "unrelated"


def count_errors(
    preds: Dict[str, dict], golds: Dict[str, dict], drop_fields: Sequence[str] = (SIDE_FIELD,)
) -> Dict[str, Counter]:
    """{field: Counter of kinds}; the key `ok` holds the correct ones."""
    out: Dict[str, Counter] = {}
    for stem, gold in golds.items():
        for key in gold:
            if key not in drop_fields:
                out.setdefault(key, Counter())[classify(preds[stem], gold, key) or "ok"] += 1
    return out


def without_marks(record: dict) -> dict:
    """The record with every value stripped of diacritics, for a tone-insensitive score."""
    return {k: strip_marks(normalize_text(v)) for k, v in (record or {}).items()}


def label_suspects(by_model: Dict[str, List[Dict[str, dict]]], golds: Dict[str, dict]) -> List[Dict[str, str]]:
    """Fields where every backbone gives one and the same answer, and the label another.

    `by_model` holds, per backbone, the predictions of each seed; a backbone speaks when more
    than half of its seeds agree. Names of images and fields only, never a field value."""
    if len(by_model) < 2:
        return []
    out = []
    for stem in sorted(golds):
        for key, label in golds[stem].items():
            if key == SIDE_FIELD:
                continue
            answers = set()
            for seeds in by_model.values():
                # An unparsed output is no answer; an explicit blank is one.
                value, votes = Counter(
                    normalize_text(preds[stem].get(key)) if preds[stem] else None
                    for preds in seeds).most_common(1)[0]
                answers.add(value if votes * 2 > len(seeds) else None)
            if len(answers) == 1 and (answer := answers.pop()) is not None and answer != normalize_text(label):
                out.append({"image": stem, "field": key})
    return out


# What a person may answer after looking at the photo of a flagged field.
VERDICTS: Dict[str, str] = {
    "bia": "Model bịa giá trị",
    "doc_sai": "Model đọc sai chữ có trên thẻ",
    "nhan_sai": "Nhãn sai, model đúng",
    "ca_hai_sai": "Nhãn và model đều sai",
    "khong_doc_duoc": "Ảnh không đọc được",
}


def fields_to_review(by_model: Dict[str, List[Dict[str, dict]]], golds: Dict[str, dict]) -> List[Dict[str, str]]:
    """Answers a person must check against the photo: values the rules call invented, and
    labels every model contradicts. One row per different answer. Holds field values."""
    suspects = {(row["image"], row["field"]) for row in label_suspects(by_model, golds)}
    rows: Dict[Tuple[str, ...], Dict[str, str]] = {}
    for model, seeds in by_model.items():
        for preds in seeds:
            for stem, gold in golds.items():
                for key in gold:
                    if key == SIDE_FIELD or not (kind := classify(preds[stem], gold, key)):
                        continue
                    if kind not in ("invented", "unrelated") and (stem, key) not in suspects:
                        continue
                    answer = normalize_text((preds[stem] or {}).get(key))
                    rows.setdefault((stem, key, model, answer), {
                        "image": stem, "field": key, "model": model, "kind": kind,
                        "label": normalize_text(gold[key]), "answer": answer, "verdict": "",
                    })
    return [rows[k] for k in sorted(rows)]


def keep_verdicts(rows: List[Dict[str, str]], old: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Carry over what a person already decided. A decided row stays even when it is no longer
    flagged: correcting a wrong label must not erase the finding that it was wrong."""
    key = lambda r: (r["image"], r["field"], r["model"], r["answer"])
    decided = {key(r): r for r in old if r["verdict"]}
    fresh = [decided.pop(key(r), r) for r in rows]
    return sorted([*fresh, *decided.values()], key=key)


def verdicts_to_markdown(rows: List[Dict[str, str]]) -> List[str]:
    if not rows:
        return ["Không có trường nào cần người mở ảnh.", ""]
    models = sorted({r["model"] for r in rows})
    count = Counter((r["model"], r["verdict"] if r["verdict"] in VERDICTS else "") for r in rows)
    lines = ["| Kết luận của người xem ảnh | " + " | ".join(models) + " |", "|" + "---|" * (len(models) + 1)]
    for code, title in {**VERDICTS, "": "Chưa xem"}.items():
        lines.append(f"| {title} | " + " | ".join(str(count[m, code] or "-") for m in models) + " |")
    return [*lines, "", "> Đếm theo đáp án khác nhau, gộp các seed: hai seed cùng trả lời một giá trị thì tính một.", ""]


def mean_errors(by_seed: Sequence[Dict[str, dict]], golds: Dict[str, dict]) -> Dict[str, Dict[str, float]]:
    """{field: {kind: errors in one run}}, averaged over the seeds of one model."""
    total: Dict[str, Counter] = {}
    for preds in by_seed:
        for key, counts in count_errors(preds, golds).items():
            total.setdefault(key, Counter()).update(counts)
    return {key: {kind: c[kind] / len(by_seed) for kind in ERROR_KINDS if c[kind]} for key, c in total.items()}


def _count(value: float) -> str:
    return "-" if not value else f"{value:.1f}".rstrip("0").rstrip(".")


def errors_to_markdown(runs: Sequence[Tuple[str, Dict[str, Dict[str, float]]]]) -> List[str]:
    """Tables of (name, mean_errors): kinds by run, then kinds by field for each run."""
    kinds = {name: Counter() for name, _ in runs}
    for name, errors in runs:
        for counts in errors.values():
            kinds[name].update(counts)
    totals = {name: sum(c.values()) for name, c in kinds.items()}
    lines = ["| Loại lỗi | " + " | ".join(name for name, _ in runs) + " |", "|" + "---|" * (len(runs) + 1)]
    for kind, title in ERROR_KINDS.items():
        cells = [f"{_count(kinds[n][kind])} ({kinds[n][kind] / totals[n]:.0%})" if kinds[n][kind] else "-"
                 for n, _ in runs]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines += ["| **Tổng số trường sai** | " + " | ".join(_count(totals[n]) for n, _ in runs) + " |", "",
              "> Mỗi trường sai thuộc đúng một loại, lấy loại đứng trước trong bảng; không tính `mat_the`. "
              "Máy chỉ so dự đoán với nhãn, không nhìn ảnh, nên \"nghi bịa\" cần người mở ảnh để kết luận.", ""]
    for name, errors in runs:
        used = [k for k in ERROR_KINDS if kinds[name][k]]
        if not used:
            continue
        lines += [f"**{name}, theo trường**", "",
                  "| Trường | " + " | ".join(ERROR_KINDS[k] for k in used) + " |", "|" + "---|" * (len(used) + 1)]
        lines += [f"| `{key}` | " + " | ".join(_count(counts.get(k, 0)) for k in used) + " |"
                  for key, counts in errors.items() if counts]
        lines.append("")
    return lines


def suspects_to_markdown(suspects: List[Dict[str, str]]) -> List[str]:
    if not suspects:
        return ["Không có trường nào mà mọi model cùng đáp án nhưng khác nhãn.", ""]
    fields: Dict[str, List[str]] = {}
    for row in suspects:
        fields.setdefault(row["field"], []).append(row["image"])
    return [f"{len(suspects)} trường mà mọi model fine-tuned cho cùng một đáp án nhưng khác nhãn. "
            "Mở ảnh để biết nhãn sai hay model sai:", "",
            *(f"- `{field}` ({len(images)}): {', '.join(images)}" for field, images in fields.items()), ""]
