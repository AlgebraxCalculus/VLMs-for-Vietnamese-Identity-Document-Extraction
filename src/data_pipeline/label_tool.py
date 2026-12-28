"""Gradio UI for reviewing and fixing the draft labels produced by `auto_label.py`."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr

from src.data_pipeline.card_split import image_stem, label_issues, suspect_cards
from src.utils.cccd_schema import (
    BACK_FIELDS,
    FRONT_FIELDS,
    SIDE_FIELD,
    CardSide,
    infer_side_from_filename,
)
from src.utils.metrics import normalize_text

# One fixed set of textboxes is rendered for both sides.
ALL_FIELDS: List[str] = FRONT_FIELDS + BACK_FIELDS + [SIDE_FIELD]

# Backward compatibility: old drafts stored "ngay_het_han".
FIELD_ALIASES: Dict[str, str] = {"co_gia_tri_den": "ngay_het_han"}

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

    Every `idx` is a position in `order`. With `suspect_only`, `order` holds just the front
    images whose labels look wrong, card by card. The progress of that second pass is kept
    in `_meta.recheck`, because all these images are already marked `reviewed`.
    """

    def __init__(
        self,
        jsonl_path: Path,
        image_root: Path,
        front_dir: Optional[Path] = None,
        back_dir: Optional[Path] = None,
        suspect_only: bool = False,
    ) -> None:
        self.jsonl_path = jsonl_path
        self.image_root = image_root
        self.front_dir = front_dir
        self.back_dir = back_dir
        self.records: List[dict] = self._load()
        self.suspect_only = suspect_only
        self.order: List[int] = list(range(len(self.records)))
        # Suspect mode only: position → (card number, records of every photo of that card).
        self._card: List[Tuple[int, List[dict]]] = []
        if suspect_only:
            self._queue_suspects()
        self._thumb_cache: Dict[str, str] = {}
        self._thumb_dir = Path(tempfile.mkdtemp(prefix="cccd_label_thumbs_"))

    def _queue_suspects(self) -> None:
        if any(infer_side_from_filename(Path(r["image"]).name) != CardSide.FRONT
               for r in self.records):
            raise ValueError("Chế độ ảnh đáng nghi chỉ dùng cho file nhãn mặt trước")
        row = {image_stem(r["image"]): i for i, r in enumerate(self.records)}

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

    def _load(self) -> List[dict]:
        records: List[dict] = []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        if not records:
            raise ValueError(f"File draft rỗng: {self.jsonl_path}")
        return records

    def save_all(self) -> None:
        """Rewrite the file in place; Drive's FUSE has no atomic rename and duplicates files."""
        if self.suspect_only:
            # The labels before the second pass: a safety copy, and the baseline from which
            # the share of corrected labels can be counted.
            backup = self.jsonl_path.with_name(self.jsonl_path.name + ".bak_recheck")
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
        if self.suspect_only:
            return not meta["recheck"]["done"]
        return not meta.get("reviewed", False)

    def explain(self, idx: int) -> str:
        """HTML: what is wrong with the current label, and what the card's other photos say."""
        if not self.suspect_only:
            return ""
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
        return len(label_issues(self.records)) if self.suspect_only else 0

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
        parsed = _labels(rec)

        fields = {k: _to_str(parsed.get(k)) for k in ALL_FIELDS}
        for new_key, old_key in FIELD_ALIASES.items():
            if not fields.get(new_key) and parsed.get(old_key) is not None:
                fields[new_key] = _to_str(parsed.get(old_key))

        img_abs = self._thumbnail(self._resolve_image(rec["image"]))

        reviewed = not self.needs_review(idx)
        status = (
            f"Ảnh {idx + 1}/{self.count()} | "
            f"mặt: {rec.get('_meta', {}).get('side', '?')} | "
            f"{'✅ đã duyệt' if reviewed else '⚠️ chưa duyệt'} | "
            f"Tiến độ: {self.num_reviewed()}/{self.count()}"
        )
        if self.suspect_only:
            n, card = self._card[idx]
            place = next(i for i, r in enumerate(card, 1) if r is rec)
            status = (f"Thẻ {n}/{self._card[-1][0]}, ảnh {place}/{len(card)} "
                      f"({Path(rec['image']).name}) | {status}")
        return img_abs, fields, status

    def update_record(self, idx: int, edited: Dict[str, str]) -> None:
        """Overwrite record `idx` with the edited values and mark it reviewed."""
        rec = self.record(idx)
        side_val = (edited.get(SIDE_FIELD) or "").strip().lower()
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

        rec["conversations"][1]["value"] = json.dumps(clean, ensure_ascii=False)
        rec.setdefault("_meta", {})["reviewed"] = True
        rec["_meta"]["parse_ok"] = True
        if self.suspect_only:
            rec["_meta"]["recheck"]["done"] = True


def _labels(rec: dict) -> dict:
    try:
        return json.loads(rec["conversations"][1]["value"])
    except json.JSONDecodeError:
        return {}


def _to_str(value: object) -> str:
    if value is None:
        return ""
    return str(value)


def build_ui(store: LabelStore) -> gr.Blocks:
    with gr.Blocks(title="CCCD Label Reviewer") as demo:
        gr.Markdown("## 🪪 CCCD Label Reviewer — duyệt & sửa nhãn draft")
        idx_state = gr.State(0)

        with gr.Row():
            with gr.Column(scale=1):
                image_view = gr.Image(label="Ảnh CCCD", type="filepath", height=420)
                status_box = gr.Textbox(label="Trạng thái", interactive=False)
                issue_box = gr.HTML(visible=store.suspect_only)
            with gr.Column(scale=1):
                field_boxes: Dict[str, gr.Textbox] = {
                    k: gr.Textbox(label=k, lines=2 if "noi" in k or "que" in k else 1)
                    for k in ALL_FIELDS
                }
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
            return [img, status, store.explain(idx), idx] + [fields[k] for k in ALL_FIELDS]

        def all_done() -> str:
            left = store.num_unresolved()
            return "🎉 Đã duyệt hết toàn bộ" + (f", còn {left} ảnh có nhãn đáng nghi" if left else "")

        def on_save(idx: int, *values: str) -> list:
            edited = dict(zip(ALL_FIELDS, values))
            store.update_record(idx, edited)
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

        outputs = [image_view, status_box, issue_box, idx_state] + [field_boxes[k] for k in ALL_FIELDS]

        save_btn.click(
            on_save,
            inputs=[idx_state] + [field_boxes[k] for k in ALL_FIELDS],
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
        "--suspect_only", action="store_true",
        help="Chỉ mở ảnh mặt trước có nhãn đáng nghi, xếp theo thẻ",
    )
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
        suspect_only=args.suspect_only,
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
