"""How much did the image-level split inflate the first results?

Real photographs only, fine-tuned runs, content fields. The old test photos are divided into
those whose card was also in the old training set and those whose card was not; the last column
is the new, card-level result. Old runs keep the labels they were scored with.

    python scripts/compare_splits.py --side front --old_result_dir result_front \\
        --old_dataset_dir data/dataset/Front --manifest data/split/card_split.json \\
        --new result_card/summary/front/comparison_front.json --out result_card/summary/front/splits_front.md
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_pipeline.card_split import audit, image_stem, load_jsonl, load_manifest  # noqa: E402
from src.utils.card_stats import bootstrap_ci, card_draws, card_scores  # noqa: E402
from src.utils.cccd_schema import SIDE_FIELD  # noqa: E402

logger = logging.getLogger(__name__)


def score(rows: Dict[str, dict], stems: List[str], card_of: Dict[str, str], n_boot: int, seed: int) -> Optional[dict]:
    if not stems:
        return None
    correct, total = card_scores({s: rows[s].get("pred") or {} for s in stems},
                                 {s: rows[s]["gold"] for s in stems}, card_of, (SIDE_FIELD,))
    return {"fa": float(correct.sum() / total.sum()), "images": len(stems), "cards": len(total),
            "ci": bootstrap_ci(correct, total, card_draws(len(total), n_boot, seed))}


def old_scores(result_dir: Path, dataset_dir: Path, manifest: dict, side: str, n_boot: int, seed: int) -> dict:
    """{model: {all, seen, unseen}} on the real photos of the old test set."""
    images = manifest["images"]
    stems_of = lambda split: {image_stem(r["image"]) for r in load_jsonl(dataset_dir / f"{split}.jsonl")}
    split_stems = {split: stems_of(split) for split in ("train", "val", "test")}
    found = audit(split_stems, manifest)
    real = {s for s, row in images.items() if row["origin"] == "real"}
    card_of = {s: row["card"] for s, row in images.items()}
    out = {}
    for path in sorted(result_dir.glob(f"eval_*_ft_{side}_preds.jsonl")):
        rows = {image_stem(r["image"]): r for r in load_jsonl(path)}
        if rows.keys() != split_stems["test"]:
            raise ValueError(f"{path.name} không chấm trên {dataset_dir / 'test.jsonl'}")
        out[path.name[len("eval_"):-len(f"_ft_{side}_preds.jsonl")]] = {
            name: score(rows, sorted(real & set(stems)), card_of, n_boot, seed)
            for name, stems in (("all", found["seen"] + found["unseen"]), ("seen", found["seen"]),
                                ("unseen", found["unseen"]))}
    return out


def to_markdown(old: dict, new: dict, side: str) -> str:
    def cell(value: Optional[dict]) -> str:
        return "-" if value is None else f"{value['fa']:.2%} [{value['ci'][0]:.2%}, {value['ci'][1]:.2%}]"

    first = next(iter(old.values()))
    count = lambda v: "0 ảnh" if v is None else f"{v['images']} ảnh / {v['cards']} thẻ"
    lines = [
        f"# Chia theo ảnh và chia theo thẻ: {'mặt trước' if side == 'front' else 'mặt sau'}", "",
        "FA trên ảnh thật, không tính `mat_the`, model đã fine-tune, CI 95% lấy mẫu lại theo thẻ.", "",
        f"| Model | Chia theo ảnh ({count(first['all'])}) | Thẻ đã có trong train ({count(first['seen'])}) | "
        f"Thẻ chưa có trong train ({count(first['unseen'])}) | Chia theo thẻ ({new['n_images']} ảnh / {new['n_cards']} thẻ) |",
        "|" + "---|" * 5,
    ]
    for model, row in old.items():
        run = new["runs"].get(f"{model}/fine_tuned")
        lines.append(f"| {model} | {cell(row['all'])} | {cell(row['seen'])} | {cell(row['unseen'])} | "
                     f"{cell(run and {'fa': run['fa_content'], 'ci': run['fa_ci']})} |")
    return "\n".join(lines) + ("\n\n> Hai tập test khác nhau, và bản cũ chỉ có một seed, nhãn chưa sửa. "
                               "Chênh lệch giữa hai cột ngoài cùng vì vậy không chỉ do rò rỉ thẻ.\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="So kết quả chia theo ảnh với chia theo thẻ")
    parser.add_argument("--side", required=True, choices=("front", "back"))
    parser.add_argument("--old_result_dir", required=True)
    parser.add_argument("--old_dataset_dir", required=True, help="Thư mục có train/val/test.jsonl của bản chia cũ")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--new", required=True, help="comparison_<side>.json của compare_seeds.py")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--stat_seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        old = old_scores(Path(args.old_result_dir), Path(args.old_dataset_dir), load_manifest(Path(args.manifest)),
                         args.side, args.n_boot, args.stat_seed)
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    if not old:
        logger.error("Không có eval_*_ft_%s_preds.jsonl trong %s", args.side, args.old_result_dir)
        return 1
    new = json.loads(Path(args.new).read_text(encoding="utf-8"))
    Path(args.out).write_text(to_markdown(old, new, args.side), encoding="utf-8")
    logger.info("Đã so %d model → %s", len(old), args.out)
    return 0


if __name__ == "__main__":
    from src.utils.console import force_utf8_output

    force_utf8_output()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    raise SystemExit(main())
