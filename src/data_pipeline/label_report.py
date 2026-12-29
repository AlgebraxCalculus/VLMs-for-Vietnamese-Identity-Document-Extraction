"""How good the labels are: share corrected in the second look, agreement between the two
annotators of the test set, and how their disagreements were settled.

    python -m src.data_pipeline.label_report --draft data/draft/Front_draft.jsonl \
        --split_manifest data/split/card_split.json

Reads the files `label_tool` leaves next to the draft. The report names images and fields
only, never a value read from a card.
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.data_pipeline.card_split import (
    front_keys, group_by_card, image_stem, load_jsonl, load_manifest,
)
from src.utils.cccd_schema import BACK_FIELDS, FRONT_FIELDS, CardSide, infer_side_from_filename
from src.utils.error_analysis import strip_marks
from src.utils.metrics import normalize_text, safe_parse

logger = logging.getLogger(__name__)

# Copies of the draft from before the second look, and from before settling.
RECHECK_BACKUP = ".bak_recheck"
SETTLE_BACKUP = ".bak_settle"
# Old drafts stored "ngay_het_han".
FIELD_ALIASES: Dict[str, str] = {"co_gia_tri_den": "ngay_het_han"}

Labels = Dict[str, Dict[str, str]]


def second_path(draft: Path) -> Path:
    """Front_draft.jsonl → Front_second.jsonl, the file of the second annotator."""
    return draft.with_name(draft.stem.replace("_draft", "") + "_second.jsonl")


def backup_path(draft: Path, suffix: str) -> Path:
    return draft.with_name(draft.name + suffix)


def field_values(rec: dict, fields: List[str]) -> Dict[str, str]:
    """Values as the metrics compare them: case and spacing do not count."""
    gold = safe_parse(rec["conversations"][1]["value"])
    return {k: normalize_text(gold.get(k) or gold.get(FIELD_ALIASES.get(k, ""))) for k in fields}


def labels_of(records: List[dict], fields: List[str]) -> Labels:
    return {image_stem(r["image"]): field_values(r, fields) for r in records}


def corrections(before: Labels, after: Labels, stems: List[str], fields: List[str]) -> Dict[str, dict]:
    """Per field: labels changed among `stems`, and those that changed in diacritics only."""
    out = {}
    for k in fields:
        changed = [s for s in stems if before[s][k] != after[s][k]]
        out[k] = {"n": len(stems), "changed": len(changed),
                  "marks_only": sum(strip_marks(before[s][k]) == strip_marks(after[s][k]) for s in changed)}
    return out


def kappa(a: List[str], b: List[str]) -> Optional[float]:
    """Cohen's kappa; None when both annotators gave one and the same value throughout."""
    n = len(a)
    left, right = Counter(a), Counter(b)
    expected = sum(left[v] * right[v] for v in left) / (n * n)
    if expected == 1:
        return None
    return (sum(x == y for x, y in zip(a, b)) / n - expected) / (1 - expected)


def agreement(first: Labels, second: Labels, fields: List[str]) -> dict:
    stems = sorted(first.keys() & second.keys())
    per_field = {}
    for k in fields:
        a, b = [first[s][k] for s in stems], [second[s][k] for s in stems]
        per_field[k] = {
            "same": sum(x == y for x, y in zip(a, b)),
            "same_plain": sum(strip_marks(x) == strip_marks(y) for x, y in zip(a, b)),
            "kappa": kappa(a, b) if stems else None,
        }
    return {"n": len(stems), "fields": per_field,
            "whole_image": sum(first[s] == second[s] for s in stems)}


def settled(first: Labels, second: Labels, final: Labels, stems: List[str],
            fields: List[str]) -> Dict[str, Counter]:
    """Whose value was kept, over the fields the two annotators read differently."""
    out: Dict[str, Counter] = {k: Counter() for k in fields}
    for s in stems:
        for k in fields:
            if first[s][k] == second[s][k]:
                # Looking again at an image can also correct a value both had wrong.
                out[k]["both_wrong"] += final[s][k] != first[s][k]
                continue
            kept = {first[s][k]: "first", second[s][k]: "second"}.get(final[s][k], "neither")
            out[k][kept] += 1
    return out


def cards_across_splits(front: List[dict], manifest: dict) -> List[List[str]]:
    """Cards that the current labels, unlike those used for the split, place in two splits."""
    images = manifest["images"]
    keys = {image_stem(r["image"]): front_keys(safe_parse(r["conversations"][1]["value"]))
            for r in front}
    keys = {s: k for s, k in keys.items() if s in images and images[s]["origin"] == "real"}
    return [g for g in group_by_card(keys) if len({images[s]["split"] for s in g}) > 1]


def _pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.1%})" if whole else "–"


def _corrections_table(rows: Dict[str, dict]) -> List[str]:
    lines = ["| Trường | Đã sửa | Trong đó chỉ khác dấu |", "|---|---|---|"]
    lines += [f"| `{k}` | {_pct(r['changed'], r['n'])} | {r['marks_only']} |" for k, r in rows.items()]
    n, changed = sum(r["n"] for r in rows.values()), sum(r["changed"] for r in rows.values())
    return lines + [f"| **Tổng** | {_pct(changed, n)} | {sum(r['marks_only'] for r in rows.values())} |", ""]


def build_report(draft: Path, manifest: Optional[dict] = None) -> str:
    current = load_jsonl(draft)
    side = infer_side_from_filename(image_stem(current[0]["image"]))
    fields = FRONT_FIELDS if side == CardSide.FRONT else BACK_FIELDS
    meta = {image_stem(r["image"]): r.get("_meta", {}) for r in current}
    final = labels_of(current, fields)
    settle_backup = backup_path(draft, SETTLE_BACKUP)
    # The first annotator's labels, before any of them was changed by settling.
    first = labels_of(load_jsonl(settle_backup), fields) if settle_backup.exists() else final

    lines = [f"# Kiểm nhãn: {'mặt trước' if side == CardSide.FRONT else 'mặt sau'}", "",
             "So khớp như khi chấm model: không phân biệt hoa thường và khoảng trắng.", "",
             "## 1. Duyệt lại nhãn", ""]
    recheck_backup = backup_path(draft, RECHECK_BACKUP)
    if not recheck_backup.exists():
        lines += ["Chưa duyệt lại ảnh nào.", ""]
    else:
        before = labels_of(load_jsonl(recheck_backup), fields)
        marks = {s: m["recheck"] for s, m in meta.items() if "recheck" in m}
        groups: Dict[str, List[str]] = {}
        for s, mark in marks.items():
            groups.setdefault(mark.get("origin", ""), []).append(s)
        titles = {"": "Ảnh đáng nghi", "real": "Ảnh chụp thẻ thật", "synth": "Mẫu ngẫu nhiên ảnh tổng hợp"}
        for origin in sorted(groups):
            done = [s for s in groups[origin] if marks[s]["done"]]
            lines += [f"**{titles[origin]}:** đã duyệt {len(done)}/{len(groups[origin])} ảnh.", "",
                      *_corrections_table(corrections(before, first, done, fields))]
        rest = [s for s in first if s in before and not marks.get(s, {}).get("done")]
        other = sum(r["changed"] for r in corrections(before, first, rest, fields).values())
        if other:
            lines += [f"Ngoài các ảnh trên còn {other} trường đã đổi khi duyệt thường.", ""]
        if "" in groups:
            lines += ["Tỷ lệ này tính trên ảnh được chọn vì đáng nghi, nên cao hơn tỷ lệ sai của cả bộ.", ""]

    lines += ["## 2. Độ đồng thuận giữa hai người gán", ""]
    path = second_path(draft)
    rows = [r for r in load_jsonl(path)] if path.exists() else []
    done_rows = [r for r in rows if r.get("_meta", {}).get("reviewed")]
    if manifest:
        test = {s for s, v in manifest["images"].items() if v["split"] == "test" and s in final}
        done_rows = [r for r in done_rows if image_stem(r["image"]) in test]
    if not done_rows:
        lines += ["Người thứ hai chưa gán ảnh nào.", ""]
    else:
        second = labels_of(done_rows, fields)
        result = agreement(first, second, fields)
        n = result["n"]
        lines += [f"{n}{f'/{len(test)}' if manifest else ''} ảnh test được người thứ hai gán mà không thấy "
                  f"nhãn cũ. Cả ảnh giống hệt: {_pct(result['whole_image'], n)}.", "",
                  "| Trường | Trùng khớp | Không xét dấu | Kappa |", "|---|---|---|---|"]
        for k, r in result["fields"].items():
            value = "–" if r["kappa"] is None else f"{r['kappa']:.3f}"
            lines.append(f"| `{k}` | {_pct(r['same'], n)} | {_pct(r['same_plain'], n)} | {value} |")
        same = sum(r["same"] for r in result["fields"].values())
        plain = sum(r["same_plain"] for r in result["fields"].values())
        total = n * len(fields)
        lines += [f"| **Tổng** | {_pct(same, total)} | {_pct(plain, total)} | |", "",
                  "Kappa bỏ trống khi cả hai người luôn ghi cùng một giá trị. Nhãn của người thứ nhất "
                  "bắt đầu từ bản nháp do model tạo, nhãn của người thứ hai thì không.", ""]

        apart = [s for s in second if first[s] != second[s]]
        closed = [s for s in apart if meta[s].get("settle", {}).get("done")]
        lines += ["## 3. Chốt các chỗ lệch", "", f"Đã chốt {len(closed)}/{len(apart)} ảnh.", ""]
        if closed:
            lines += ["| Trường | Theo người 1 | Theo người 2 | Khác cả hai | Cả hai cùng sai |",
                      "|---|---|---|---|---|"]
            for k, c in settled(first, second, final, closed, fields).items():
                lines.append(f"| `{k}` | {c['first']} | {c['second']} | {c['neither']} | {c['both_wrong']} |")
            lines.append("")

    noted = sorted({image_stem(r["image"]) for r in current + rows if r.get("_meta", {}).get("note")})
    if noted:
        lines += ["## Ảnh có ghi chú", "", ", ".join(noted), ""]

    if manifest and side == CardSide.FRONT:
        apart_cards = cards_across_splits(current, manifest)
        lines += ["## Cách chia so với nhãn hiện tại", ""]
        lines += (["Không có thẻ nào nằm ở hai tập.", ""] if not apart_cards else
                  [f"⚠️ {len(apart_cards)} thẻ nằm ở hai tập theo nhãn hiện tại, cần chia lại trước khi train:",
                   "", *(f"- {', '.join(g)}" for g in apart_cards), ""])
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Báo cáo tỷ lệ nhãn đã sửa và độ đồng thuận")
    parser.add_argument("--draft", required=True, type=Path, help="Front_draft.jsonl hoặc Back_draft.jsonl")
    parser.add_argument("--split_manifest", type=Path, default=None, help="card_split.json, nếu đã chia")
    parser.add_argument("--out", type=Path, default=None, help="Mặc định <Front|Back>_label_report.md cạnh file draft")
    args = parser.parse_args(argv)
    manifest = load_manifest(args.split_manifest) if args.split_manifest else None
    text = build_report(args.draft, manifest)
    out = args.out or args.draft.with_name(args.draft.stem.replace("_draft", "") + "_label_report.md")
    out.write_text(text, encoding="utf-8")
    logger.info("Đã ghi báo cáo → %s", out)
    return 0


if __name__ == "__main__":
    from src.utils.console import force_utf8_output

    force_utf8_output()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    raise SystemExit(main())
