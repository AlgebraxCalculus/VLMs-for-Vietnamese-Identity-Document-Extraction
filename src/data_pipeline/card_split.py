"""Assign every image to train/val/test so that no physical card spans two splits.

    make    group both sides by card and write the split manifest
    audit   measure how many test cards of an existing dataset also occur in train
    labels  list images whose labels look wrong or contradict another photo of the card

Front cards are identified by the labelled `so_cccd`, linked further by name + birth date
so that a typo in one label cannot separate two photos of a card. Back cards carry no ID
field, so the number comes from the original file names, or from the machine-readable zone
of an OCR cache. Synthetic images, of either side, only ever go to train.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from src.utils.cccd_schema import CardSide, infer_side_from_filename
from src.utils.metrics import normalize_text, safe_parse

logger = logging.getLogger(__name__)

SPLITS: Tuple[str, ...] = ("train", "val", "test")

# Line 1 of the MRZ: IDVNM + last 9 digits + check digit + full 12-digit number.
_MRZ_NUMBER = re.compile(r"(\d{9})\d(\d{12})")
_AUG_SUFFIX = re.compile(r"_aug\d+$")


class SplitError(RuntimeError):
    """The split cannot be made (or used) without risking a card in two splits."""


def image_stem(image_path: str) -> str:
    """File stem of the original image, for any path style and any augmented copy."""
    name = re.split(r"[\\/]", str(image_path))[-1]
    return _AUG_SUFFIX.sub("", Path(name).stem)


def load_jsonl(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _squash(value: object) -> str:
    """Lower-case, no diacritics, no punctuation: tolerant key for names and dates."""
    text = str(value or "").lower().replace("đ", "d")
    text = unicodedata.normalize("NFD", text)
    return re.sub(r"[^a-z0-9]", "", text)


def front_keys(gold: dict) -> Set[str]:
    """Keys that tie a front image to its card; sharing any one means the same card."""
    keys: Set[str] = set()
    number = re.sub(r"\D", "", str(gold.get("so_cccd") or ""))
    if len(number) == 12:
        keys.add(f"id:{number}")
    name, born = _squash(gold.get("ho_va_ten")), _squash(gold.get("ngay_sinh"))
    if name and name not in ("null", "none") and re.fullmatch(r"\d{8}", born):
        keys.add(f"person:{name}:{born}")
    return keys


def mrz_card_number(lines: Iterable[str]) -> Optional[str]:
    """Card number from OCR lines, or None unless the MRZ confirms it against itself."""
    found: Set[str] = set()
    for line in lines:
        for short, full in _MRZ_NUMBER.findall(re.sub(r"\s", "", line)):
            if full.endswith(short):
                found.add(full)
    return found.pop() if len(found) == 1 else None


def card_numbers_from_ocr(cache_paths: Iterable[Path]) -> Dict[str, str]:
    """{stem: card number} over several OCR caches; engines that disagree cancel out."""
    votes: Dict[str, Set[str]] = defaultdict(set)
    for path in cache_paths:
        for rec in load_jsonl(path):
            number = mrz_card_number(item.get("text", "") for item in rec.get("lines", []))
            if number:
                votes[image_stem(rec["image"])].add(number)
    return {stem: next(iter(v)) for stem, v in votes.items() if len(v) == 1}


def card_numbers_from_names(names: Iterable[str]) -> Dict[str, str]:
    """{stem: card number} from the original back photos, which were named by card number
    and then renumbered cccd_back_1..N in file-name order."""
    ordered = sorted(names)
    numbers: Dict[str, str] = {}
    for i, name in enumerate(ordered, 1):
        found = re.findall(r"(?<!\d)\d{12}(?!\d)", Path(name).stem)
        if len(found) != 1:
            raise SplitError(
                f"File thứ {i} trong thư mục ảnh gốc mặt sau không mang đúng một số thẻ 12 "
                f"chữ số → không suy ra được thứ tự đánh số. Dùng --back_ocr."
            )
        numbers[f"cccd_back_{i}"] = found[0]
    return numbers


def merge_back_numbers(
    by_name: Dict[str, str], by_ocr: Dict[str, str], min_checked: int = 20
) -> Dict[str, str]:
    """File-name numbers rest on an assumed order, so OCR must confirm a sample of them."""
    if not by_name:
        return dict(by_ocr)
    common = sorted(by_name.keys() & by_ocr.keys())
    wrong = [s for s in common if by_name[s] != by_ocr[s]]
    if wrong:
        raise SplitError(
            f"Số thẻ theo tên file khác số đọc từ MRZ ở {len(wrong)}/{len(common)} ảnh "
            f"(vd {wrong[:3]}) → thứ tự đánh số không như giả định"
        )
    if len(common) < min_checked:
        raise SplitError(
            f"Chỉ đối chiếu được {len(common)} ảnh giữa tên file và MRZ (cần ≥ {min_checked})"
        )
    logger.info("Số thẻ theo tên file khớp MRZ ở %d/%d ảnh đối chiếu", len(common), len(common))
    return {**by_ocr, **by_name}


def is_template_front(gold: dict) -> bool:
    """2024-layout front: none of these three fields is printed on it. In this dataset
    every such image was rendered on one blank template, none is a photograph."""
    return not any(
        normalize_text(gold.get(k)) for k in ("que_quan", "noi_thuong_tru", "co_gia_tri_den")
    )


def template_outliers(paths: Dict[str, Path], tolerance: float = 12.0) -> List[str]:
    """Images that do not share the common background, i.e. may be real 2024 photographs."""
    from PIL import Image, ImageChops, ImageStat

    # Header band of the card: printed background only, no personal data.
    def header(path: Path):
        with Image.open(path) as img:
            img = img.convert("L")
            w, h = img.size
            return (w, h), img.crop((0, 0, w, int(h * 0.4))).resize((64, 24))

    heads = {stem: header(path) for stem, path in sorted(paths.items())}
    if not heads:
        return []
    size = Counter(v[0] for v in heads.values()).most_common(1)[0][0]
    reference = next(v[1] for v in heads.values() if v[0] == size)
    return [
        stem for stem, (dims, head) in heads.items()
        if dims != size or ImageStat.Stat(ImageChops.difference(head, reference)).mean[0] > tolerance
    ]


def unique_records(records: List[dict]) -> List[dict]:
    """Drop exact repeats of a record; two different labels for one image are an error."""
    first: Dict[str, dict] = {}
    for rec in records:
        stem = image_stem(rec["image"])
        if stem not in first:
            first[stem] = rec
        elif _gold(first[stem]) != _gold(rec):
            raise SplitError(f"'{stem}' có hai nhãn khác nhau trong file nhãn")
    if len(first) < len(records):
        logger.warning("Bỏ %d dòng nhãn lặp lại", len(records) - len(first))
    return list(first.values())


def _gold(rec: dict) -> dict:
    return safe_parse(rec["conversations"][1]["value"])


def group_by_card(keys_by_stem: Dict[str, Set[str]]) -> List[List[str]]:
    """Connected components of images that share at least one key."""
    parent: Dict[str, str] = {stem: stem for stem in keys_by_stem}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first_owner: Dict[str, str] = {}
    for stem in sorted(keys_by_stem):
        for key in sorted(keys_by_stem[stem]):
            owner = first_owner.setdefault(key, stem)
            parent[find(stem)] = find(owner)

    groups: Dict[str, List[str]] = defaultdict(list)
    for stem in sorted(keys_by_stem):
        groups[find(stem)].append(stem)
    return sorted(groups.values())


def assign_splits(
    groups: List[List[str]],
    side_of: Dict[str, str],
    ratios: Tuple[float, float, float],
    seed: int,
    back_ratios: Optional[Tuple[float, float, float]] = None,
) -> List[str]:
    """One split per group. Ratios count images, and hold within front-only, back-only
    and two-sided cards separately so that each side gets its share of the test set.
    `back_ratios` replaces `ratios` for back-only cards."""
    strata: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    for i, group in enumerate(groups):
        strata[tuple(sorted({side_of[s] for s in group}))].append(i)

    rng = random.Random(seed)
    result = ["train"] * len(groups)
    for stratum in sorted(strata):
        order = strata[stratum]
        rng.shuffle(order)
        total = sum(len(groups[i]) for i in order)
        share = back_ratios if back_ratios and stratum == ("back",) else ratios
        quota = {"test": total * share[2], "val": total * share[1]}
        filled = Counter()
        for i in order:
            for split in ("test", "val"):
                if filled[split] < quota[split]:
                    result[i] = split
                    break
            filled[result[i]] += len(groups[i])
    return result


def build_manifest(
    front: List[dict],
    back: List[dict],
    back_numbers: Dict[str, str],
    synthetic: Set[str],
    ratios: Tuple[float, float, float],
    seed: int,
    overrides: Optional[Dict[str, str]] = None,
    drop_unresolved: bool = False,
    back_ratios: Optional[Tuple[float, float, float]] = None,
) -> dict:
    """Split both sides together. Raises SplitError when a real card is unidentified."""
    for share in (ratios, back_ratios or ratios):
        if len(share) != 3 or min(share) < 0 or abs(sum(share) - 1.0) > 1e-6:
            raise SplitError("Tỷ lệ split phải gồm 3 số không âm và cộng = 1.0")

    numbers = dict(back_numbers)
    for stem, number in (overrides or {}).items():
        if not re.fullmatch(r"\d{12}", str(number)):
            raise SplitError(f"Số thẻ nhập tay của '{stem}' phải gồm đúng 12 chữ số")
        numbers[stem] = str(number)

    keys_by_stem: Dict[str, Set[str]] = {}
    side_of: Dict[str, str] = {}
    synth_stems: List[str] = []
    unresolved: List[str] = []

    for side, records in (("front", front), ("back", back)):
        expected = CardSide.FRONT if side == "front" else CardSide.BACK
        for rec in records:
            stem = image_stem(rec["image"])
            if infer_side_from_filename(stem) != expected:
                raise SplitError(f"'{stem}' nằm trong file nhãn {side} nhưng tên không khớp mặt thẻ")
            if stem in side_of:
                raise SplitError(f"'{stem}' xuất hiện hai lần trong file nhãn")
            side_of[stem] = side
            if stem in synthetic:
                synth_stems.append(stem)
                continue
            keys = front_keys(_gold(rec)) if side == "front" else set()
            if stem in numbers:
                keys.add(f"id:{numbers[stem]}")
            if keys:
                keys_by_stem[stem] = keys
            else:
                unresolved.append(stem)

    if unresolved and not drop_unresolved:
        raise UnresolvedCards(sorted(unresolved))

    groups = group_by_card(keys_by_stem)
    splits = assign_splits(groups, side_of, ratios, seed, back_ratios)

    images: Dict[str, dict] = {}
    # Running numbers, not hashes: a hashed 12-digit number can be brute-forced.
    for i, (group, split) in enumerate(zip(groups, splits), 1):
        for stem in group:
            images[stem] = {"split": split, "card": f"card_{i:04d}", "origin": "real"}
    for stem in synth_stems:
        images[stem] = {"split": "train", "card": f"synthetic_{stem}", "origin": "synthetic"}

    return {
        "ratios": list(ratios),
        "back_ratios": list(back_ratios or ratios),
        "seed": seed,
        "summary": summarize(images, side_of),
        "dropped": sorted(unresolved),
        "images": {stem: images[stem] for stem in sorted(images)},
    }


class UnresolvedCards(SplitError):
    def __init__(self, stems: List[str]) -> None:
        super().__init__(f"{len(stems)} ảnh thật chưa xác định được số thẻ")
        self.stems = stems


def summarize(images: Dict[str, dict], side_of: Dict[str, str]) -> dict:
    """Images and distinct cards per side and split: the numbers the paper must report."""
    out: dict = {}
    for side in ("front", "back"):
        out[side] = {}
        for split in SPLITS:
            rows = [v for s, v in images.items() if side_of[s] == side and v["split"] == split]
            real = [v for v in rows if v["origin"] == "real"]
            out[side][split] = {
                "images": len(rows),
                "real_images": len(real),
                "real_cards": len({v["card"] for v in real}),
                "max_photos_per_card": max(Counter(v["card"] for v in real).values(), default=0),
            }
    return out


def load_manifest(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if "images" not in manifest:
        raise SplitError(f"{path} không phải manifest của card_split")
    return manifest


def split_by_manifest(records: List[dict], manifest: dict) -> Dict[str, List[dict]]:
    """Distribute records by manifest; an image the manifest does not know is an error."""
    images, dropped = manifest["images"], set(manifest.get("dropped", []))
    split: Dict[str, List[dict]] = {name: [] for name in SPLITS}
    unknown: List[str] = []
    for rec in unique_records(records):
        stem = image_stem(rec["image"])
        if stem in images:
            split[images[stem]["split"]].append(rec)
        elif stem not in dropped:
            unknown.append(stem)
    if unknown:
        raise SplitError(
            f"{len(unknown)} ảnh không có trong manifest (vd {unknown[:3]}). "
            f"Nhãn đã đổi sau khi chia → chạy lại card_split make."
        )
    return split


def audit(split_stems: Dict[str, Set[str]], manifest: dict) -> dict:
    """Which test images show a card that train (or val) has already shown the model."""
    images = manifest["images"]
    cards = {
        name: {images[s]["card"] for s in stems if s in images}
        for name, stems in split_stems.items()
    }
    test = sorted(split_stems["test"])
    known = [s for s in test if s in images]
    seen = [s for s in known if images[s]["card"] in cards["train"]]
    return {
        "n_test": len(test),
        "n_test_unidentified": len(test) - len(known),
        "n_test_cards": len(cards["test"]),
        "n_test_seen_in_train": len(seen),
        "n_test_cards_in_train": len(cards["test"] & cards["train"]),
        "n_test_cards_in_val": len(cards["test"] & cards["val"]),
        "n_val_cards_in_train": len(cards["val"] & cards["train"]),
        "seen": seen,
        "unseen": [s for s in known if s not in set(seen)],
    }


def label_issues(front: List[dict]) -> Dict[str, List[str]]:
    """{stem: issue codes} for front labels worth reopening. Codes only, no field values."""
    issues: Dict[str, List[str]] = defaultdict(list)
    gold = {image_stem(r["image"]): _gold(r) for r in front}
    for stem, g in gold.items():
        number = re.sub(r"\D", "", str(g.get("so_cccd") or ""))
        born = str(g.get("ngay_sinh") or "")
        if len(number) != 12:
            issues[stem].append("so_cccd_khong_du_12_so")
        # Digits 5-6 of the number are the last two digits of the birth year.
        elif re.fullmatch(r"\d{2}/\d{2}/\d{4}", born) and number[4:6] != born[-2:]:
            issues[stem].append("so_cccd_lech_nam_sinh")
        for key in ("ngay_sinh", "co_gia_tri_den"):
            value = normalize_text(g.get(key))
            if value and value != "không thời hạn" and not re.fullmatch(r"\d{2}/\d{2}/\d{4}", value):
                issues[stem].append(f"{key}_sai_dinh_dang")

    keys = {stem: front_keys(g) for stem, g in gold.items()}
    for group in group_by_card({stem: k for stem, k in keys.items() if k}):
        fields = sorted({k for stem in group for k in gold[stem]})
        for key in fields:
            if len({normalize_text(gold[stem].get(key)) for stem in group}) > 1:
                for stem in group:
                    issues[stem].append(f"{key}_khac_anh_cung_the")
    return {stem: issues[stem] for stem in sorted(issues)}


def suspect_cards(front: List[dict]) -> List[List[str]]:
    """The images of `label_issues`, one list per card."""
    issues = label_issues(front)
    keys = {image_stem(r["image"]): front_keys(_gold(r)) for r in front}
    groups = ([s for s in group if s in issues] for group in group_by_card(keys))
    return [group for group in groups if group]


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _reviewed(path: Path) -> List[dict]:
    """Same filter as prepare_dataset, so both see the same images."""
    return unique_records(
        [r for r in load_jsonl(path) if r.get("_meta", {}).get("reviewed", False)]
    )


def _ratios(text: str) -> Tuple[float, ...]:
    return tuple(float(x) for x in text.split(","))


def cmd_make(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.exists() and not args.overwrite:
        logger.error(
            "%s đã tồn tại. Đổi cách chia sau khi đã train sẽ làm hỏng phép so sánh; "
            "thêm --overwrite nếu thật sự muốn chia lại.", out,
        )
        return 1

    with open(args.provenance, "r", encoding="utf-8") as f:
        labels = json.load(f)["nhan"]
    synthetic = {stem for stem, origin in labels.items() if origin == "synth"}
    front, back = _reviewed(Path(args.front)), _reviewed(Path(args.back))

    templates = {image_stem(r["image"]): Path(r["image"]) for r in front
                 if is_template_front(_gold(r))}
    if templates and args.front_dir:
        paths = {stem: Path(args.front_dir) / re.split(r"[\\/]", str(p))[-1]
                 for stem, p in templates.items()}
        odd = template_outliers(paths)
        if odd:
            logger.error("%d ảnh mẫu 2024 không cùng phôi (vd %s): có thể là ảnh chụp thật, "
                         "cần xem lại trước khi chia", len(odd), odd[:5])
            return 1
    elif templates:
        logger.warning("Chưa kiểm tra bằng ảnh rằng %d ảnh mẫu 2024 là ảnh dựng "
                       "(thêm --front_dir)", len(templates))
    synthetic |= templates.keys()

    unlabeled = [s for s in (image_stem(r["image"]) for r in back) if s not in labels]
    if unlabeled:
        logger.error("%d ảnh mặt sau không có trong file provenance (vd %s)",
                     len(unlabeled), unlabeled[:3])
        return 1

    overrides = {}
    if args.id_overrides:
        with open(args.id_overrides, "r", encoding="utf-8") as f:
            # An empty value is a line the reviewer has not filled in yet.
            overrides = {k: v for k, v in json.load(f).items() if v}

    try:
        by_name = {}
        if args.back_names_dir:
            by_name = card_numbers_from_names(
                p.name for p in Path(args.back_names_dir).iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")
            )
        numbers = merge_back_numbers(
            by_name, card_numbers_from_ocr(Path(p) for p in args.back_ocr))
        manifest = build_manifest(
            front, back, numbers, synthetic,
            _ratios(args.ratios), args.seed, overrides, args.drop_unresolved,
            _ratios(args.back_ratios) if args.back_ratios else None,
        )
    except UnresolvedCards as exc:
        todo = out.with_name("unresolved_cards.json")
        _write_json(todo, {stem: "" for stem in exc.stems})
        logger.error(
            "%s. Mở từng ảnh trong %s, điền số thẻ 12 chữ số, lưu thành file khác rồi "
            "truyền qua --id_overrides (file này chứa số CCCD thật, không commit). "
            "Hoặc thêm --drop_unresolved để loại các ảnh này.", exc, todo,
        )
        return 1
    except SplitError as exc:
        logger.error("%s", exc)
        return 1

    _write_json(out, manifest)
    for side, per_split in manifest["summary"].items():
        for name, row in per_split.items():
            logger.info("[%s/%s] %s", side, name, row)
    if manifest["dropped"]:
        logger.warning("Đã loại %d ảnh chưa rõ số thẻ", len(manifest["dropped"]))
    logger.info("✅ Đã ghi cách chia → %s", out)
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    root = Path(args.dataset_dir)
    stems = {
        name: {image_stem(r["image"]) for r in load_jsonl(root / f"{name}.jsonl")}
        for name in SPLITS
    }
    report = audit(stems, load_manifest(Path(args.manifest)))
    for key, value in report.items():
        if not isinstance(value, list):
            logger.info("%-22s %d", key, value)
    if args.out:
        _write_json(Path(args.out), report)
        logger.info("Danh sách ảnh test đã thấy/chưa thấy thẻ → %s", args.out)

    overlap = (report["n_test_cards_in_train"] + report["n_test_cards_in_val"]
               + report["n_val_cards_in_train"])
    if args.strict and (overlap or report["n_test_unidentified"]):
        logger.error("❌ Còn thẻ nằm ở nhiều split hoặc ảnh test chưa rõ thẻ")
        return 1
    return 0


def cmd_labels(args: argparse.Namespace) -> int:
    issues = label_issues(_reviewed(Path(args.front)))
    counts = Counter(code for codes in issues.values() for code in codes)
    for code, n in counts.most_common():
        logger.info("%-34s %d ảnh", code, n)
    _write_json(Path(args.out), issues)
    logger.info("%d ảnh nên mở lại → %s", len(issues), args.out)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chia train/val/test theo thẻ vật lý")
    sub = parser.add_subparsers(dest="command", required=True)

    make = sub.add_parser("make", help="Gom ảnh theo thẻ và ghi manifest")
    make.add_argument("--front", required=True, help="Front_draft.jsonl đã duyệt")
    make.add_argument("--back", required=True, help="Back_draft.jsonl đã duyệt")
    make.add_argument("--back_ocr", required=True, nargs="+",
                      help="Một hoặc nhiều cache *_ocr.jsonl của ảnh mặt sau thật")
    make.add_argument("--back_names_dir", default=None,
                      help="Thư mục ảnh gốc mặt sau có tên chứa số thẻ (Data/Back_new)")
    make.add_argument("--front_dir", default=None,
                      help="Thư mục ảnh mặt trước, để xác nhận ảnh mẫu 2024 là ảnh dựng")
    make.add_argument("--provenance", required=True, help="provenance_back.json (notebook 05)")
    make.add_argument("--out", required=True)
    make.add_argument("--ratios", default="0.7,0.1,0.2",
                      help="Tỷ lệ train,val,test tính trên ảnh chụp thẻ thật")
    make.add_argument("--back_ratios", default=None,
                      help="Tỷ lệ riêng cho ảnh thật mặt sau, mặc định như --ratios")
    make.add_argument("--seed", type=int, default=42,
                      help="Seed của cách chia; giữ cố định khi đổi seed huấn luyện")
    make.add_argument("--id_overrides", default=None, help="JSON {tên ảnh: số thẻ} nhập tay")
    make.add_argument("--drop_unresolved", action="store_true",
                      help="Loại ảnh chưa rõ số thẻ khỏi mọi split")
    make.add_argument("--overwrite", action="store_true")
    make.set_defaults(run=cmd_make)

    check = sub.add_parser("audit", help="Đo số thẻ trùng giữa các split của một dataset")
    check.add_argument("--manifest", required=True)
    check.add_argument("--dataset_dir", required=True, help="Thư mục có train/val/test.jsonl")
    check.add_argument("--out", default=None, help="Ghi danh sách ảnh seen/unseen ra JSON")
    check.add_argument("--strict", action="store_true", help="Báo lỗi nếu còn trùng thẻ")
    check.set_defaults(run=cmd_audit)

    labels = sub.add_parser("labels", help="Liệt kê ảnh mặt trước có nhãn đáng nghi")
    labels.add_argument("--front", required=True)
    labels.add_argument("--out", required=True)
    labels.set_defaults(run=cmd_labels)
    return parser.parse_args()


if __name__ == "__main__":
    from src.utils.console import force_utf8_output

    # Must run before basicConfig: logging handlers capture sys.stderr at that point.
    force_utf8_output()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ns = parse_args()
    raise SystemExit(ns.run(ns))
