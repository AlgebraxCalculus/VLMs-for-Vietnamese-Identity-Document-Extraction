"""Split reviewed labels into train/val/test and augment the train split only."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm

from src.data_pipeline.card_split import load_manifest, split_by_manifest
from src.models.vlm_registry import preprocess_image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def group_key(image_path: str) -> str:
    """Image-level grouping of the original experiments; photos of one card can leak
    across splits. Use --split_manifest for the card-level split."""
    return Path(image_path).stem

def load_reviewed(input_path: Path, require_reviewed: bool) -> List[dict]:
    records: List[dict] = []
    skipped = 0

    with open(input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in tqdm(lines, desc="📂 Đang load dữ liệu"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if require_reviewed and not rec.get("_meta", {}).get("reviewed", False):
            skipped += 1
            continue
        records.append(rec)

    if skipped:
        logger.warning("Bỏ qua %d record CHƯA duyệt tay", skipped)
    logger.info("Đã load %d record hợp lệ", len(records))
    return records

def split_groups(
    records: List[dict], ratios: Tuple[float, float, float], seed: int
) -> Dict[str, List[dict]]:
    assert abs(sum(ratios) - 1.0) < 1e-6, "Tỷ lệ split phải cộng = 1.0"

    groups: Dict[str, List[dict]] = defaultdict(list)
    for rec in records:
        groups[group_key(rec["image"])].append(rec)

    keys = sorted(groups.keys())
    random.Random(seed).shuffle(keys)

    n = len(keys)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    buckets = {
        "train": keys[:n_train],
        "val": keys[n_train : n_train + n_val],
        "test": keys[n_train + n_val :],
    }
    split: Dict[str, List[dict]] = {}
    for name, gkeys in buckets.items():
        split[name] = [rec for k in gkeys for rec in groups[k]]
        logger.info("[%s] %d ảnh", name, len(split[name]))
    return split

def augment_image(img: Image.Image, rng: random.Random) -> Image.Image:
    out = img.rotate(rng.uniform(-3, 3), expand=False, fillcolor=(255, 255, 255))
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.85, 1.15))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.85, 1.15))
    out = ImageEnhance.Sharpness(out).enhance(rng.uniform(0.8, 1.4))
    if rng.random() < 0.3:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    return out

def make_clean_record(rec: dict, image_path: str) -> dict:
    return {
        "image": str(image_path).replace("\\", "/"),
        "conversations": rec["conversations"],
    }

def augment_train(
    train_records: List[dict], aug_dir: Path, image_root: Path, n_aug: int, seed: int
) -> List[dict]:
    if n_aug <= 0:
        return train_records

    aug_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    out: List[dict] = list(train_records)

    for rec in tqdm(train_records, desc=f"🖼️ Đang Augment (x{n_aug})"):
        src = (image_root / rec["image"])
        if not src.exists():
            src = Path(rec["image"])
        if not src.exists():
            logger.warning("Bỏ augment, không thấy ảnh: %s", rec["image"])
            continue
        try:
            base = Image.open(src).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Bỏ augment %s: %s", src.name, exc)
            continue

        for i in range(n_aug):
            # Training applies this same resize on load, so doing it here changes no pixel the
            # model sees and keeps full-size PNG copies off Drive.
            aug_img = preprocess_image(augment_image(base, rng))
            aug_name = f"{src.stem}_aug{i}{src.suffix}"
            aug_path = aug_dir / aug_name
            aug_img.save(aug_path, quality=92)
            out.append(make_clean_record(rec, aug_path))

    logger.info("[train] augment: %d gốc → %d sau augment", len(train_records), len(out))
    return out

def write_jsonl(records: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in tqdm(records, desc=f"💾 Đang ghi {path.name}"):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("Đã ghi %d record → %s", len(records), path)

def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dataset_key(args: argparse.Namespace) -> dict:
    """Inputs that decide the content of the dataset."""
    return {
        "labels_sha256": sha256_file(args.input),
        "split_manifest_sha256": sha256_file(args.split_manifest) if args.split_manifest else None,
        "n_aug": args.n_aug,
        "seed": args.seed,
    }

def is_up_to_date(info_path: Path, key: dict) -> bool:
    if not info_path.exists():
        return False
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    return all(info.get(k) == v for k, v in key.items())

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split 80/10/10 + augment train-only")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out_dir", default="data/dataset")
    parser.add_argument("--aug_dir", default="data/aug")
    parser.add_argument("--image_root", default=".")
    parser.add_argument("--n_aug", type=int, default=2)
    parser.add_argument("--ratios", default="0.8,0.1,0.1",
                        help="Chỉ dùng khi KHÔNG có --split_manifest")
    parser.add_argument("--split_manifest", default=None,
                        help="Manifest của card_split: chia theo thẻ thay vì theo ảnh")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow_unreviewed", action="store_true")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    ratios = tuple(float(x) for x in args.ratios.split(","))
    image_root = Path(args.image_root)
    out_dir = Path(args.out_dir)
    info_path = out_dir / "dataset_info.json"

    key = dataset_key(args)
    # Only for the card-level split: the legacy ratios are not part of the key.
    if args.split_manifest:
        if is_up_to_date(info_path, key):
            logger.info("✅ Dataset đã khớp nhãn và cách chia hiện tại, không tạo lại: %s", out_dir)
            return
        info_path.unlink(missing_ok=True)

    records = load_reviewed(Path(args.input), require_reviewed=not args.allow_unreviewed)
    if not records:
        logger.error("Không có record nào để xử lý!")
        return

    if args.split_manifest:
        split = split_by_manifest(records, load_manifest(Path(args.split_manifest)))
        for name, recs in split.items():
            logger.info("[%s] %d ảnh (chia theo thẻ)", name, len(recs))
        # The draft stores absolute paths of the account that labelled it. Names only here:
        # every later step looks them up in its own image folder, whoever runs it.
        split = {name: [{**r, "image": r["image"].replace("\\", "/").rsplit("/", 1)[-1]} for r in recs]
                 for name, recs in split.items()}
        missing = [r["image"] for r in split["train"] if not (image_root / r["image"]).is_file()]
        if missing:
            logger.error("Không thấy %d/%d ảnh train trong %s (vd %s). --image_root phải là thư "
                         "mục ảnh của mặt thẻ này", len(missing), len(split["train"]), image_root, missing[0])
            raise SystemExit(1)
    else:
        logger.warning("⚠ Chia theo ẢNH: ảnh của cùng một thẻ có thể nằm ở cả train và test")
        split = split_groups(records, ratios, args.seed)

    for name in ("val", "test"):
        clean = [make_clean_record(r, r["image"]) for r in split[name]]
        write_jsonl(clean, out_dir / f"{name}.jsonl")

    train_clean = [make_clean_record(r, r["image"]) for r in split["train"]]
    train_aug = augment_train(train_clean, Path(args.aug_dir), image_root, args.n_aug, args.seed)
    write_jsonl(train_aug, out_dir / "train.jsonl")

    # Written last, so its presence means augmentation ran to the end.
    info = {
        **key,
        "n_images": {name: len(recs) for name, recs in split.items()},
        "n_train_after_aug": len(train_aug),
    }
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    logger.info("✅ Hoàn tất. Dataset tại: %s/", out_dir)

if __name__ == "__main__":
    main()
