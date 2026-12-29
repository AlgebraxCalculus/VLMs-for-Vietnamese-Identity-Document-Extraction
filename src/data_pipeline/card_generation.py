"""Which of the three card generations does each real photo show?

    barcode   2016 card: Vietnamese titles only, no machine-readable lines on the back
    chip      2021 card: every title is also printed in English
    2024      identity card: renamed titles, residence printed on the back

The answer is read from the titles printed on the card, as found in saved OCR lines. A photo
whose titles are not legible enough is listed for a person instead of being guessed.

    python -m src.data_pipeline.card_generation ocr  ...   read the cards not covered yet
    python -m src.data_pipeline.card_generation make ...   decide, and count per split
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

from src.data_pipeline.card_split import SPLITS, image_stem, load_jsonl, load_manifest
from src.utils.cccd_schema import CardSide, infer_side_from_filename
from src.utils.error_analysis import strip_marks

logger = logging.getLogger(__name__)

GENERATIONS: Dict[str, str] = {
    "barcode": "Mã vạch (2016)",
    "chip": "Gắn chip (2021)",
    "2024": "Căn cước (2024)",
}

_FRONT_2024 = ("sodinhdanhcanhan", "personalidentificationnumber")
_FRONT_ENGLISH = ("identitycard", "fullname", "dateofbirth", "nationality", "placeoforigin",
                  "placeofresidence", "dateofexpiry", "socialistrepublic", "independence", "freedom")
_FRONT_VIETNAMESE = ("cancuoccongdan", "hovaten", "namsinh", "quequan", "noithuongtru",
                     "gioitinh", "cogiatriden", "quoctich")
_BACK_2024 = ("bocongan", "ministryofpublicsecurity", "noicutru", "placeofresidence",
              "noidangkykhaisinh", "placeofbirth")
_BACK_CHIP = ("idvnm", "personalidentification", "indexfinger", "dateofissue")
_BACK_VIETNAMESE = ("dacdiemnhandang", "ngontro", "cuctruongcuccanhsat")


def _squash(texts: Iterable[str]) -> str:
    return re.sub(r"[^a-z0-9]", "", strip_marks(" ".join(texts)).lower())


def read_generation(texts: Iterable[str], side: str) -> Optional[str]:
    """Generation from all OCR lines of one photo, or None when they do not settle it."""
    text = _squash(texts)
    found = lambda titles: sum(t in text for t in titles)
    if side == "front":
        if found(_FRONT_2024):
            return "2024"
        # One English title alone may be a misread; none at all needs proof of legibility.
        if (english := found(_FRONT_ENGLISH)) >= 2:
            return "chip"
        return "barcode" if english == 0 and found(_FRONT_VIETNAMESE) >= 3 else None
    if found(_BACK_2024):
        return "2024"
    if found(_BACK_CHIP):
        return "chip"
    return "barcode" if found(_BACK_VIETNAMESE) >= 2 else None


def side_of(stem: str) -> str:
    return "front" if infer_side_from_filename(stem) == CardSide.FRONT else "back"


def real_photos(manifest: dict) -> Dict[str, dict]:
    return {s: row for s, row in manifest["images"].items() if row["origin"] == "real"}


def read_caches(paths: Iterable[Path]) -> Dict[str, List[str]]:
    """{stem: text of every OCR line}, joining the engines that read the same photo."""
    texts: Dict[str, List[str]] = defaultdict(list)
    for path in paths:
        for row in load_jsonl(path):
            texts[image_stem(row["image"])] += [line["text"] for line in row.get("lines", [])]
    return texts


def decide(manifest: dict, texts: Dict[str, List[str]], overrides: Optional[Dict[str, str]] = None) -> dict:
    """Generation of every real photo. A photo that was not read, or not legibly, takes the
    generation of the other photos of its card when those agree."""
    photos, overrides = real_photos(manifest), overrides or {}
    if unknown := set(overrides) - set(photos):
        raise ValueError(f"{len(unknown)} ảnh nhập tay không phải ảnh thật trong manifest (vd {sorted(unknown)[0]})")
    if wrong := set(overrides.values()) - set(GENERATIONS):
        raise ValueError(f"Thế hệ thẻ không hợp lệ: {sorted(wrong)}. Chọn {sorted(GENERATIONS)}")

    read = {s: read_generation(texts[s], side_of(s)) for s in photos if s in texts}
    read = {s: g for s, g in {**read, **overrides}.items() if g}
    by_card: Dict[str, Set[str]] = defaultdict(set)
    for stem, generation in read.items():
        by_card[photos[stem]["card"]].add(generation)

    images, unresolved = {}, []
    for stem in sorted(photos):
        mates = by_card[photos[stem]["card"]]
        if stem in read:
            images[stem] = read[stem]
        elif len(mates) == 1:
            images[stem] = next(iter(mates))
        else:
            unresolved.append(stem)
    # One number on two layouts is a renewed card, or a misread title: a person decides.
    mixed = {card: sorted(s for s in photos if photos[s]["card"] == card)
             for card, found in sorted(by_card.items()) if len(found) > 1}
    return {
        "images": images, "unresolved": unresolved, "mixed_cards": mixed,
        "n_read": len(read), "summary": summarize(manifest, images),
    }


def summarize(manifest: dict, generation: Dict[str, str]) -> dict:
    """{side: {split: {generation: {images, cards}}}}, real photos only."""
    out: dict = {side: {split: {} for split in SPLITS} for side in ("front", "back")}
    cards = defaultdict(set)
    counts: Counter = Counter()
    for stem, row in real_photos(manifest).items():
        key = (side_of(stem), row["split"], generation.get(stem, "unknown"))
        counts[key] += 1
        cards[key].add(row["card"])
    for (side, split, name), n in sorted(counts.items()):
        out[side][split][name] = {"images": n, "cards": len(cards[side, split, name])}
    return out


def to_markdown(summary: dict) -> str:
    names = {**GENERATIONS, "unknown": "Chưa rõ"}
    lines = ["Ảnh thật / số thẻ", "", "| Mặt | Tập | " + " | ".join(names.values()) + " |", "|" + "---|" * (len(names) + 2)]
    for side, splits in summary.items():
        for split, row in splits.items():
            cells = [f"{row[g]['images']} / {row[g]['cards']}" if g in row else "-" for g in names]
            lines.append(f"| {side} | {split} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def photos_to_read(manifest: dict, side: str, done: Set[str]) -> List[str]:
    """One photo for each card of this side that has none in `done`."""
    photos = {s: r for s, r in real_photos(manifest).items() if side_of(s) == side}
    covered = {photos[s]["card"] for s in done if s in photos}
    first: Dict[str, str] = {}
    for stem in sorted(photos):
        first.setdefault(photos[stem]["card"], stem)
    return [stem for card, stem in first.items() if card not in covered]


def cmd_ocr(args: argparse.Namespace) -> int:
    """Append to `--out` after every photo, so an interrupted session continues."""
    from PIL import Image
    from tqdm import tqdm

    from src.baselines.ocr_registry import build_engine, preprocess_for_ocr, resolve

    out = Path(args.out)
    done = {image_stem(r["image"]) for p in [*args.have, out] if Path(p).exists() for r in load_jsonl(Path(p))}
    todo = photos_to_read(load_manifest(Path(args.manifest)), args.side, done)
    if args.limit:
        todo = todo[:args.limit]
    logger.info("Còn %d thẻ mặt %s cần đọc", len(todo), args.side)
    if not todo:
        return 0
    files = {p.stem: p for p in Path(args.image_root).iterdir() if p.is_file()}
    if missing := [s for s in todo if s not in files]:
        logger.error("Không thấy %d ảnh trong %s (vd %s)", len(missing), args.image_root, missing[0])
        return 1
    engine = build_engine(resolve(args.engine), use_gpu=args.gpu)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as f:
        for stem in tqdm(todo, desc="OCR", unit="ảnh"):
            image = Image.open(files[stem]).convert("RGB")
            preprocess_for_ocr(image)
            started = time.perf_counter()
            lines = engine.read(image)
            f.write(json.dumps({"image": files[stem].name, "side": args.side,
                                "ms": round((time.perf_counter() - started) * 1000, 1),
                                "lines": [line.as_dict() for line in lines]}, ensure_ascii=False) + "\n")
            f.flush()
    return 0


def cmd_make(args: argparse.Namespace) -> int:
    overrides = json.loads(Path(args.overrides).read_text(encoding="utf-8")) if args.overrides else {}
    try:
        result = decide(load_manifest(Path(args.manifest)), read_caches(map(Path, args.ocr)), overrides)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(to_markdown(result["summary"]))
    if result["unresolved"]:
        logger.warning("%d ảnh chưa rõ thế hệ, mở ảnh rồi ghi vào file --overrides: %s",
                       len(result["unresolved"]), ", ".join(result["unresolved"][:10]))
    if result["mixed_cards"]:
        logger.warning("%d số thẻ có ảnh thuộc hai thế hệ (cấp đổi thẻ, hoặc OCR đọc nhầm): %s",
                       len(result["mixed_cards"]), "; ".join(", ".join(v) for v in list(result["mixed_cards"].values())[:5]))
    logger.info("Đã ghi thế hệ của %d ảnh thật → %s", len(result["images"]), out)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Thế hệ thẻ của từng ảnh thật")
    sub = parser.add_subparsers(dest="command", required=True)
    ocr = sub.add_parser("ocr", help="Đọc một ảnh cho mỗi thẻ chưa có OCR")
    ocr.add_argument("--manifest", required=True)
    ocr.add_argument("--side", required=True, choices=("front", "back"))
    ocr.add_argument("--image_root", required=True)
    ocr.add_argument("--have", nargs="*", default=[], help="Các file *_ocr.jsonl đã có")
    ocr.add_argument("--engine", default="paddleocr")
    ocr.add_argument("--gpu", action="store_true")
    ocr.add_argument("--limit", type=int, default=0)
    ocr.add_argument("--out", required=True)
    ocr.set_defaults(run=cmd_ocr)
    make = sub.add_parser("make", help="Xác định thế hệ và đếm theo tập")
    make.add_argument("--manifest", required=True)
    make.add_argument("--ocr", nargs="+", required=True, help="Các file *_ocr.jsonl")
    make.add_argument("--overrides", default=None, help='JSON {"cccd_front_1": "chip"} do người xem ảnh ghi')
    make.add_argument("--out", required=True)
    make.set_defaults(run=cmd_make)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    from src.utils.console import force_utf8_output

    force_utf8_output()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    raise SystemExit(main())
