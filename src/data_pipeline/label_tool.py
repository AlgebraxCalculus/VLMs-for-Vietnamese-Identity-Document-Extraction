"""Gradio UI for reviewing and fixing the draft labels produced by `auto_label.py`.

`mode` picks the images to open:

    all      every image of the file
    suspect  front images whose labels look wrong, card by card
    back     every real back photo, then a random sample of the synthetic ones
    second   the test set with empty fields, for a second annotator, saved to its own file
    settle   test images the two annotators read differently, with both readings shown
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr

from src.data_pipeline.card_split import (
    image_stem,
    label_issues,
    load_jsonl,
    load_manifest,
    suspect_cards,
)
from src.data_pipeline.label_report import (
    FIELD_ALIASES,
    RECHECK_BACKUP,
    SETTLE_BACKUP,
    backup_path,
    field_values,
    second_path,
)
from src.utils.cccd_schema import (
    BACK_FIELDS,
    FRONT_FIELDS,
    SIDE_FIELD,
    CardSide,
    fields_for_side,
    infer_side_from_filename,
)
from src.utils.metrics import normalize_text

# One fixed set of textboxes is rendered for both sides.
ALL_FIELDS: List[str] = FRONT_FIELDS + BACK_FIELDS + [SIDE_FIELD]

# mode → (key in `_meta` holding its progress, suffix of the copy made before the first save)
PASSES: Dict[str, Tuple[str, str]] = {
    "suspect": ("recheck", RECHECK_BACKUP),
    "back": ("recheck", RECHECK_BACKUP),
    "settle": ("settle", SETTLE_BACKUP),
}
MODES: Tuple[str, ...] = ("all", "suspect", "back", "second", "settle")
# Copy made by notebook 01 before one `noi_cap` string was written into every back label.
NOI_CAP_BACKUP = ".bak_noicap"

RULES = """
- Ghi đúng chữ in trên thẻ, kể cả dấu. Không sửa theo chính tả hay tên địa danh hiện nay.
- Một trường in trên nhiều dòng: nối các dòng bằng `, `. Dòng kết thúc bằng `-` thì bỏ dấu đó và nối liền.
- Ngày ghi dạng DD/MM/YYYY. Thẻ in "Không thời hạn" thì ghi đúng như vậy.
- Số CCCD in thiếu chữ số thì ghi đúng như in, không tự thêm.
- Thẻ không in mục đó thì để trống. Thẻ in câu "Không có đặc điểm nhận dạng" thì ghi đúng câu đó.
- Không đọc được thì để trống và ghi lý do vào ô Ghi chú, không đoán.
"""

THUMB_MAX_PX: int = 1600

_DIFFERS = "_khac_anh_cung_the"
ISSUE_TEXT: Dict[str, str] = {
    "so_cccd_khong_du_12_so": (
        "số CCCD không đủ 12 chữ số. Ghi đúng số in trên ảnh: có ảnh dựng in thiếu "
        "chữ số, khi đó giữ nguyên nhãn"
    ),
    "so_cccd_lech_nam_sinh": "chữ số 5–6 của số CCCD không khớp năm sinh",
    "ngay_sinh_sai_dinh_dang": "ngày sinh sai định dạng DD/MM/YYYY",
    "co_gia_tri_den_sai_dinh_dang": "ngày hết hạn sai định dạng DD/MM/YYYY",
}


class LabelStore:
    """Holds every record in memory and rewrites the whole JSONL on save.

    Every `idx` is a position in `order`, the records opened by `mode`. The images of the
    `suspect`, `back` and `settle` passes are already marked `reviewed`, so each of these
    keeps its own progress in `_meta`.
    """

    def __init__(
        self,
        jsonl_path: Path,
        image_root: Path,
        front_dir: Optional[Path] = None,
        back_dir: Optional[Path] = None,
        mode: str = "all",
        provenance: Optional[Path] = None,
        split_manifest: Optional[Path] = None,
        synth_sample: int = 100,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode phải là một trong {', '.join(MODES)}")
        self.jsonl_path = jsonl_path
        self.image_root = image_root
        self.front_dir = front_dir
        self.back_dir = back_dir
        self.mode = mode
        self.records: List[dict] = self._load(jsonl_path)
        self.order: List[int] = list(range(len(self.records)))
        # Suspect mode only: position → (card number, records of every photo of that card).
        self._card: List[Tuple[int, List[dict]]] = []
        # Settle mode only: {stem: values} of each annotator.
        self._readings: Tuple[Dict[str, dict], Dict[str, dict]] = ({}, {})
        self._old_noi_cap: Dict[str, str] = {}
        if mode == "suspect":
            self._queue_suspects()
        elif mode == "back":
            self._queue_back(provenance, synth_sample)
        elif mode == "second":
            self._start_second(split_manifest)
        elif mode == "settle":
            self._queue_disagreements(split_manifest)
        # The file may hold an image twice; both lines must keep the same label.
        self._same_image: Dict[str, List[dict]] = {}
        for rec in self.records:
            self._same_image.setdefault(image_stem(rec["image"]), []).append(rec)
        self._thumb_cache: Dict[str, str] = {}
        self._thumb_dir = Path(tempfile.mkdtemp(prefix="cccd_label_thumbs_"))

    def side(self) -> CardSide:
        """The side all records share, else UNKNOWN."""
        sides = {infer_side_from_filename(image_stem(r["image"])) for r in self.records}
        return sides.pop() if len(sides) == 1 else CardSide.UNKNOWN

    def _rows(self) -> Dict[str, int]:
        return {image_stem(r["image"]): i for i, r in enumerate(self.records)}

    def _queue_back(self, provenance: Optional[Path], synth_sample: int) -> None:
        if self.side() != CardSide.BACK:
            raise ValueError("Chế độ này chỉ dùng cho file nhãn mặt sau")
        if provenance is None or not Path(provenance).exists():
            raise ValueError("Cần provenance_back.json để biết ảnh nào là ảnh chụp thẻ thật")
        origin = json.loads(Path(provenance).read_text(encoding="utf-8"))["nhan"]
        row = self._rows()
        unknown = [s for s in row if s not in origin]
        if unknown:
            raise ValueError(f"{len(unknown)} ảnh không có trong {Path(provenance).name}")
        stems = sorted(row, key=_natural)
        real = [s for s in stems if origin[s] == "real"]
        synth = [s for s in stems if origin[s] != "real"]
        # Same sample every time it is opened, and it says how wrong the rest is likely to be.
        synth = sorted(random.Random(42).sample(synth, min(synth_sample, len(synth))), key=_natural)
        for stem in real + synth:
            meta = self.records[row[stem]].setdefault("_meta", {})
            meta.setdefault("recheck", {"origin": "real" if origin[stem] == "real" else "synth",
                                        "done": False})
        self.order = [row[s] for s in real + synth]
        old = backup_path(self.jsonl_path, NOI_CAP_BACKUP)
        if old.exists():
            self._old_noi_cap = {image_stem(r["image"]): _to_str(_labels(r).get("noi_cap"))
                                 for r in load_jsonl(old)}

    def _test_stems(self, split_manifest: Optional[Path]) -> List[str]:
        if split_manifest is None or not Path(split_manifest).exists():
            raise ValueError("Cần card_split.json: chia tập theo thẻ (notebook 02, mục 4) trước")
        images = load_manifest(Path(split_manifest))["images"]
        stems = [s for s in self._rows() if images.get(s, {}).get("split") == "test"]
        if not stems:
            raise ValueError("Không có ảnh test nào của mặt thẻ này trong card_split.json")
        return sorted(stems, key=_natural)

    def _start_second(self, split_manifest: Optional[Path]) -> None:
        """Swap the draft for the second annotator's own file; no draft label is kept."""
        stems = self._test_stems(split_manifest)
        images = {s: self.records[i]["image"] for s, i in self._rows().items()}
        self.jsonl_path = second_path(self.jsonl_path)
        self.records = self._load(self.jsonl_path) if self.jsonl_path.exists() else []
        row = self._rows()
        for stem in stems:
            if stem not in row:
                side = infer_side_from_filename(stem).value
                row[stem] = len(self.records)
                self.records.append({
                    "image": images[stem],
                    "conversations": [{"from": "human", "value": "<image>"},
                                      {"from": "gpt", "value": json.dumps({SIDE_FIELD: side})}],
                    "_meta": {"side": side, "reviewed": False},
                })
        # Shuffled, so that a photo is not read right after another one of the same card.
        random.Random(42).shuffle(stems)
        self.order = [row[s] for s in stems]

    def _queue_disagreements(self, split_manifest: Optional[Path]) -> None:
        path = second_path(self.jsonl_path)
        if not path.exists():
            raise ValueError(f"Chưa có {path.name}: người thứ hai chưa gán")
        fields = [k for k in fields_for_side(self.side()) if k != SIDE_FIELD]
        backup = backup_path(self.jsonl_path, SETTLE_BACKUP)
        # Once settling has begun, the first annotator's labels are only in the backup.
        first = load_jsonl(backup) if backup.exists() else self.records
        second = [r for r in load_jsonl(path) if r.get("_meta", {}).get("reviewed")]
        same = [{image_stem(r["image"]): field_values(r, fields) for r in recs}
                for recs in (first, second)]
        row = self._rows()
        self.order = [row[s] for s in self._test_stems(split_manifest)
                      if s in same[1] and same[0][s] != same[1][s]]
        if not self.order:
            raise ValueError("Không có ảnh nào hai người gán khác nhau")
        self._readings = tuple({image_stem(r["image"]): {k: _value(r, k) for k in fields}
                                for r in recs} for recs in (first, second))
        for i in self.order:
            self.records[i].setdefault("_meta", {}).setdefault("settle", {"done": False})

    def _queue_suspects(self) -> None:
        if self.side() != CardSide.FRONT:
            raise ValueError("Chế độ ảnh đáng nghi chỉ dùng cho file nhãn mặt trước")
        row = self._rows()

        # Queued images stay queued: correcting one photo of a card clears the conflict on
        # the others, which still have to be looked at in the next session.
        for card in suspect_cards(self.records):
            for stem in card:
                meta = self.records[row[stem]].setdefault("_meta", {})
                meta.setdefault("recheck", {"card": card[0], "done": False})

        cards: Dict[str, List[int]] = {}
        for i in row.values():
            mark = self.records[i].get("_meta", {}).get("recheck")
            if mark:
                cards.setdefault(mark["card"], []).append(i)
        if not cards:
            raise ValueError("Không có ảnh nào có nhãn đáng nghi")

        self.order = []
        for n, name in enumerate(sorted(cards), 1):
            members = sorted(cards[name])
            self.order += members
            self._card += [(n, [self.records[i] for i in members])] * len(members)

    def record(self, idx: int) -> dict:
        return self.records[self.order[idx]]

    def goto(self, query: str) -> Optional[int]:
        """Jump by 1-based position; returns a 0-based index or None if out of range."""
        digits = re.sub(r"\D", "", query or "")
        if not digits:
            return None
        pos = int(digits) - 1
        if 0 <= pos < self.count():
            return pos
        return None

    def _resolve_image(self, img_field: str) -> str:
        """Resolve by file name: the draft's 'image' field is an absolute Colab path."""
        name = Path(img_field).name
        side = infer_side_from_filename(name)
        search_dirs: List[Optional[Path]] = []
        if side == CardSide.BACK:
            search_dirs = [self.back_dir, self.front_dir]
        else:
            search_dirs = [self.front_dir, self.back_dir]
        for d in search_dirs:
            if d is not None:
                cand = d / name
                if cand.exists():
                    return str(cand.resolve())
        cand_root = self.image_root / img_field
        if cand_root.exists():
            return str(cand_root.resolve())
        return img_field

    def _thumbnail(self, src: str) -> str:
        """Cached thumbnail keyed by (path, mtime, size) so navigation stays fast."""
        try:
            st = os.stat(src)
        except OSError:
            return src
        key = f"{src}|{int(st.st_mtime)}|{st.st_size}"
        cached = self._thumb_cache.get(key)
        if cached and os.path.exists(cached):
            return cached
        try:
            from PIL import Image

            with Image.open(src) as im:
                im = im.convert("RGB")
                im.thumbnail((THUMB_MAX_PX, THUMB_MAX_PX))
                out = self._thumb_dir / f"{abs(hash(key))}.jpg"
                im.save(out, "JPEG", quality=85)
            self._thumb_cache[key] = str(out)
            return str(out)
        except Exception:
            return src

    @staticmethod
    def _load(path: Path) -> List[dict]:
        records = load_jsonl(path)
        if not records:
            raise ValueError(f"File nhãn rỗng: {path}")
        return records

    def save_all(self) -> None:
        """Rewrite the file in place; Drive's FUSE has no atomic rename and duplicates files."""
        if self.mode in PASSES:
            # The labels before this pass: a safety copy, and what label_report compares with.
            backup = backup_path(self.jsonl_path, PASSES[self.mode][1])
            if not backup.exists():
                shutil.copy2(self.jsonl_path, backup)
        payload = "".join(
            json.dumps(rec, ensure_ascii=False) + "\n" for rec in self.records
        )
        with open(self.jsonl_path, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())

    def count(self) -> int:
        return len(self.order)

    def num_reviewed(self) -> int:
        return sum(1 for i in range(self.count()) if not self.needs_review(i))

    def needs_review(self, idx: int) -> bool:
        meta = self.record(idx).get("_meta", {})
        if self.mode in PASSES:
            return not meta[PASSES[self.mode][0]]["done"]
        return not meta.get("reviewed", False)

    def explain(self, idx: int) -> str:
        """HTML: why this image is open, and what is already known about it."""
        if self.mode == "suspect":
            return self._explain_suspect(idx)
        if self.mode == "back":
            return self._explain_back(self.record(idx))
        if self.mode == "settle":
            return self._explain_disagreement(self.record(idx))
        if self.mode == "second":
            return "<p>Đọc ảnh và gõ lại từng trường. Đừng hỏi hay xem nhãn của người thứ nhất.</p>"
        return ""

    def _explain_back(self, rec: dict) -> str:
        labels = _labels(rec)
        items = []
        old = self._old_noi_cap.get(image_stem(rec["image"]))
        if old is not None and normalize_text(old) != normalize_text(labels.get("noi_cap")):
            items.append("<b>noi_cap</b> từng bị ghi đè hàng loạt. Trước đó nhãn là: "
                         f"{html.escape(old) or '<i>(trống)</i>'}")
        elif not rec["_meta"]["recheck"]["done"]:
            items.append("<b>noi_cap</b> từng bị ghi đè hàng loạt, đọc lại trên ảnh")
        if not normalize_text(labels.get("dac_diem_nhan_dang")):
            items.append("<b>dac_diem_nhan_dang</b> đang trống: xem thẻ có in dòng này không")
        elif normalize_text(labels["dac_diem_nhan_dang"]).startswith("không có"):
            items.append("<b>dac_diem_nhan_dang</b>: chỉ giữ câu này nếu nó được in trên thẻ")
        if not re.fullmatch(r"\d{2}/\d{2}/\d{4}", _to_str(labels.get("ngay_cap")).strip()):
            items.append("<b>ngay_cap</b> không đúng dạng DD/MM/YYYY")
        kind = "Ảnh chụp thẻ thật" if rec["_meta"]["recheck"]["origin"] == "real" else "Ảnh tổng hợp"
        return f"<p><b>{kind}</b></p><ul>{''.join(f'<li>{i}</li>' for i in items)}</ul>"

    def _explain_disagreement(self, rec: dict) -> str:
        stem = image_stem(rec["image"])
        first, second = (r[stem] for r in self._readings)
        items = "".join(
            f"<li><b>{html.escape(k)}</b><ul>"
            f"<li>Người 1: {html.escape(first[k]) or '<i>(trống)</i>'}</li>"
            f"<li>Người 2: {html.escape(second[k]) or '<i>(trống)</i>'}</li></ul></li>"
            for k in first if normalize_text(first[k]) != normalize_text(second[k])
        )
        return ("<p><b>Hai người đọc khác nhau.</b> Các ô đang ghi nhãn của người 1, sửa lại theo "
                f"ảnh rồi lưu.</p><ul>{items}</ul>")

    def _explain_suspect(self, idx: int) -> str:
        rec, (_, card) = self.record(idx), self._card[idx]
        codes = label_issues(card).get(image_stem(rec["image"]), [])
        items = []
        for code in codes:
            if not code.endswith(_DIFFERS):
                items.append(f"<li>{html.escape(ISSUE_TEXT.get(code, code))}</li>")
                continue
            field = code[: -len(_DIFFERS)]
            shown: Dict[str, str] = {}
            votes: Counter = Counter()
            for other in card:
                value = _to_str(_labels(other).get(field))
                shown.setdefault(normalize_text(value), value)
                votes[normalize_text(value)] += 1
            mine = normalize_text(_to_str(_labels(rec).get(field)))
            rows = "".join(
                f"<li>{html.escape(shown[v]) or '<i>(trống)</i>'} — {n} ảnh"
                f"{' ← <b>ảnh này</b>' if v == mine else ''}</li>"
                for v, n in votes.most_common()
            )
            items.append(f"<li><b>{html.escape(field)}</b> khác nhau giữa các ảnh cùng thẻ:"
                         f"<ul>{rows}</ul></li>")
        if not items:
            return "<p>✅ Nhãn của thẻ này đã khớp. Đối chiếu với ảnh rồi bấm Save & Next.</p>"
        return f"<p><b>⚠️ Vì sao cần mở lại</b></p><ul>{''.join(items)}</ul>"

    def num_unresolved(self) -> int:
        """Queued images whose labels still look wrong."""
        return len(label_issues(self.records)) if self.mode == "suspect" else 0

    def next_needing(self, idx: int, step: int = 1) -> Optional[int]:
        """Next unreviewed record in direction `step`, wrapping around; None if all done."""
        n = self.count()
        if n == 0:
            return None
        j = idx
        for _ in range(n):
            j = (j + step) % n
            if self.needs_review(j):
                return j
        return None

    def get_fields(self, idx: int) -> Tuple[str, Dict[str, str], str]:
        """Returns (image path, {field: value}, status line) for record `idx`."""
        rec = self.record(idx)
        fields = {k: _value(rec, k) for k in ALL_FIELDS}

        img_abs = self._thumbnail(self._resolve_image(rec["image"]))

        reviewed = not self.needs_review(idx)
        status = (
            f"Ảnh {idx + 1}/{self.count()} | "
            f"mặt: {rec.get('_meta', {}).get('side', '?')} | "
            f"{'✅ đã duyệt' if reviewed else '⚠️ chưa duyệt'} | "
            f"Tiến độ: {self.num_reviewed()}/{self.count()}"
        )
        if self.mode in ("back", "settle"):
            status = f"{Path(rec['image']).name} | {status}"
        if self.mode == "suspect":
            n, card = self._card[idx]
            place = next(i for i, r in enumerate(card, 1) if r is rec)
            status = (f"Thẻ {n}/{self._card[-1][0]}, ảnh {place}/{len(card)} "
                      f"({Path(rec['image']).name}) | {status}")
        return img_abs, fields, status

    def note(self, idx: int) -> str:
        return self.record(idx).get("_meta", {}).get("note", "")

    def update_record(self, idx: int, edited: Dict[str, str], note: Optional[str] = None) -> None:
        """Overwrite record `idx` with the edited values and mark it reviewed."""
        rec = self.record(idx)
        side_val = (edited.get(SIDE_FIELD) or "").strip().lower()
        if not side_val:   # without a side, the fields of the other side would be saved too
            side_val = infer_side_from_filename(image_stem(rec["image"])).value
        if side_val == CardSide.FRONT.value:
            keep = FRONT_FIELDS + [SIDE_FIELD]
        elif side_val == CardSide.BACK.value:
            keep = BACK_FIELDS + [SIDE_FIELD]
        else:
            keep = ALL_FIELDS

        clean: Dict[str, Optional[str]] = {}
        for k in keep:
            v = (edited.get(k) or "").strip()
            clean[k] = None if v.lower() in ("", "null", "none") else v

        note = self.note(idx) if note is None else note.strip()
        if self.mode == "second" and not note and not any(
                v for k, v in clean.items() if k != SIDE_FIELD):
            raise ValueError("Chưa nhập trường nào. Ảnh không đọc được thì ghi lý do vào ô Ghi chú")

        for same in self._same_image[image_stem(rec["image"])]:
            same["conversations"][1]["value"] = json.dumps(clean, ensure_ascii=False)
            meta = same.setdefault("_meta", {})
            meta["reviewed"] = meta["parse_ok"] = True
            meta.pop("note", None)
            if note:
                meta["note"] = note
        if self.mode in PASSES:
            rec["_meta"][PASSES[self.mode][0]]["done"] = True


def _natural(stem: str) -> List[object]:
    """Sort key that puts cccd_back_9 before cccd_back_10."""
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", stem)]


def _labels(rec: dict) -> dict:
    try:
        return json.loads(rec["conversations"][1]["value"])
    except json.JSONDecodeError:
        return {}


def _value(rec: dict, key: str) -> str:
    labels = _labels(rec)
    return _to_str(labels.get(key)) or _to_str(labels.get(FIELD_ALIASES.get(key, "")))


def _to_str(value: object) -> str:
    if value is None:
        return ""
    return str(value)


TITLES: Dict[str, str] = {
    "all": "duyệt & sửa nhãn draft",
    "suspect": "duyệt lại ảnh mặt trước đáng nghi",
    "back": "duyệt lại nhãn mặt sau",
    "second": "người thứ hai gán độc lập tập test",
    "settle": "chốt các chỗ hai người gán khác nhau",
}


def build_ui(store: LabelStore) -> gr.Blocks:
    shown = fields_for_side(store.side())
    if store.mode == "second":
        shown = [k for k in shown if k != SIDE_FIELD]
    with gr.Blocks(title="CCCD Label Reviewer") as demo:
        gr.Markdown("## 🪪 CCCD Label Reviewer — " + TITLES[store.mode])
        with gr.Accordion("Quy ước ghi nhãn", open=store.mode == "second"):
            gr.Markdown(RULES)
        idx_state = gr.State(0)

        with gr.Row():
            with gr.Column(scale=1):
                image_view = gr.Image(label="Ảnh CCCD", type="filepath", height=420)
                status_box = gr.Textbox(label="Trạng thái", interactive=False)
                issue_box = gr.HTML(visible=store.mode != "all")
            with gr.Column(scale=1):
                field_boxes: Dict[str, gr.Textbox] = {
                    k: gr.Textbox(label=k, lines=2 if "noi" in k or "que" in k else 1,
                                  visible=k in shown)
                    for k in ALL_FIELDS
                }
                note_box = gr.Textbox(label="Ghi chú (không đọc được, cần hỏi lại...)")
                with gr.Row():
                    prev_btn = gr.Button("⬅️ Prev")
                    save_btn = gr.Button("💾 Save & Next", variant="primary")
                    next_btn = gr.Button("Skip ➡️")
                only_todo = gr.Checkbox(
                    label="🔎 Chỉ duyệt ca CHƯA duyệt (Prev/Skip nhảy trong nhóm chưa duyệt)",
                    value=False,
                )
                with gr.Row():
                    jump_box = gr.Textbox(
                        label="Jump to index",
                        placeholder="Số thứ tự ảnh (1-based), vd: 17 → ảnh thứ 17",
                        scale=3,
                    )
                    jump_btn = gr.Button("🔎 Jump to index", scale=1)

        def render(idx: int, note: str = "") -> list:
            img, fields, status = store.get_fields(idx)
            if note:
                status = f"{note} | {status}"
            return [img, status, store.explain(idx), idx, store.note(idx)] + [fields[k] for k in ALL_FIELDS]

        def all_done() -> str:
            left = store.num_unresolved()
            return "🎉 Đã duyệt hết toàn bộ" + (f", còn {left} ảnh có nhãn đáng nghi" if left else "")

        def on_save(idx: int, note: str, *values: str) -> list:
            edited = dict(zip(ALL_FIELDS, values))
            try:
                store.update_record(idx, edited, note)
            except ValueError as exc:
                return render(idx, f"⚠️ {exc}")
            store.save_all()
            nxt = store.next_needing(idx, +1)
            if nxt is None:
                return render(idx, all_done())
            return render(nxt)

        def on_nav(idx: int, only_needs: bool, step: int) -> list:
            if only_needs:
                nxt = store.next_needing(idx, step)
                if nxt is None:
                    return render(idx, "🎉 Không còn ca chưa duyệt")
                return render(nxt)
            new_idx = max(0, min(idx + step, store.count() - 1))
            return render(new_idx)

        def on_jump(idx: int, query: str) -> list:
            target = store.goto(query)
            if target is None:
                return render(idx, f"⚠️ Index '{query}' ngoài phạm vi 1..{store.count()}")
            name = Path(store.record(target).get("image", "")).name
            return render(target, f"➡️ Đã tới ảnh #{target + 1} ({name})")

        def on_toggle_filter(idx: int, only_needs: bool) -> list:
            if only_needs and not store.needs_review(idx):
                nxt = store.next_needing(idx, +1)
                if nxt is not None:
                    return render(nxt)
                return render(idx, all_done())
            return render(idx)

        outputs = [image_view, status_box, issue_box, idx_state, note_box] + [field_boxes[k] for k in ALL_FIELDS]

        save_btn.click(
            on_save,
            inputs=[idx_state, note_box] + [field_boxes[k] for k in ALL_FIELDS],
            outputs=outputs,
        )
        prev_btn.click(lambda i, f: on_nav(i, f, -1), inputs=[idx_state, only_todo], outputs=outputs)
        next_btn.click(lambda i, f: on_nav(i, f, +1), inputs=[idx_state, only_todo], outputs=outputs)
        jump_btn.click(on_jump, inputs=[idx_state, jump_box], outputs=outputs)
        jump_box.submit(on_jump, inputs=[idx_state, jump_box], outputs=outputs)
        only_todo.change(on_toggle_filter, inputs=[idx_state, only_todo], outputs=outputs)

        # Start at the first unreviewed record so a session can be resumed.
        def _initial() -> list:
            start = store.next_needing(-1, +1)
            return render(start if start is not None else 0)

        demo.load(_initial, inputs=None, outputs=outputs)

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gradio CCCD label reviewer")
    parser.add_argument("--jsonl", required=True, help="File draft JSONL cần duyệt")
    parser.add_argument(
        "--image_root", default=".",
        help="Thư mục gốc để resolve trường 'image' trong JSONL (default: .)",
    )
    parser.add_argument(
        "--front_dir", default="data/Front",
        help="Thư mục ảnh MẶT TRƯỚC trên máy local (default: data/Front)",
    )
    parser.add_argument(
        "--back_dir", default="data/Back",
        help="Thư mục ảnh MẶT SAU trên máy local (default: data/Back)",
    )
    parser.add_argument(
        "--mode", choices=MODES, default="all",
        help="all: cả file; suspect: ảnh mặt trước đáng nghi; back: ảnh thật mặt sau và một mẫu "
             "ảnh tổng hợp; second: người thứ hai gán tập test; settle: chốt chỗ hai người lệch nhau",
    )
    parser.add_argument("--provenance", type=Path, default=None,
                        help="provenance_back.json, cần cho --mode back")
    parser.add_argument("--split_manifest", type=Path, default=None,
                        help="card_split.json, cần cho --mode second và settle")
    parser.add_argument("--share", action="store_true", help="Tạo link public (Colab)")
    parser.add_argument(
        "--server_port", type=int, default=None,
        help="Port cố định. Mặc định None → Gradio tự dò port trống (7860+).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    store = LabelStore(
        Path(args.jsonl),
        Path(args.image_root),
        front_dir=Path(args.front_dir),
        back_dir=Path(args.back_dir),
        mode=args.mode,
        provenance=args.provenance,
        split_manifest=args.split_manifest,
    )
    demo = build_ui(store)
    # Let Gradio serve images stored outside the working directory.
    allowed = [
        str(Path(args.image_root).resolve()),
        str(Path(args.front_dir).resolve()),
        str(Path(args.back_dir).resolve()),
    ]
    demo.launch(
        share=args.share, server_port=args.server_port, allowed_paths=allowed
    )


if __name__ == "__main__":
    main()
