"""Error kinds, tone-insensitive accuracy and accuracy without `noi_cap` for one folder of
runs, scored against the labels saved with the predictions.

    python scripts/error_report.py --result_dir result_back --side back --real_only

Meant for the image-level split of the first experiments. Runs on the card-level split get
the same tables, with intervals, from compare_seeds.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_pipeline.card_split import image_stem, is_template_front, load_jsonl  # noqa: E402
from src.utils.cccd_schema import SIDE_FIELD  # noqa: E402
from src.utils.error_analysis import (  # noqa: E402
    errors_to_markdown, label_suspects, mean_errors, suspects_to_markdown, without_marks,
)
from src.utils.metrics import evaluate  # noqa: E402

logger = logging.getLogger(__name__)


def field_accuracy(preds: Dict[str, dict], golds: Dict[str, dict], drop: tuple = ()) -> float:
    keep = lambda rec: {k: v for k, v in (rec or {}).items() if k != SIDE_FIELD and k not in drop}
    return evaluate([keep(preds[s]) for s in golds], [keep(g) for g in golds.values()]).field_accuracy


def real_images(golds: Dict[str, dict], side: str, provenance: Path) -> Dict[str, dict]:
    """Photographs only. Front renders are known by their layout, back ones by the provenance file."""
    if side == "front":
        return {s: g for s, g in golds.items() if not is_template_front(g)}
    with open(provenance, "r", encoding="utf-8") as f:
        origin = json.load(f)["nhan"]
    return {s: g for s, g in golds.items() if origin[s] == "real"}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phân loại lỗi cho một thư mục kết quả")
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--side", required=True, choices=("front", "back"))
    parser.add_argument("--real_only", action="store_true", help="Chỉ tính ảnh chụp thẻ thật")
    parser.add_argument("--provenance", default=None,
                        help="Mặc định <result_dir>/provenance_<side>.json, chỉ dùng cho mặt sau")
    parser.add_argument("--out", default=None, help="Mặc định <result_dir>/error_report_<side>[_real].md")
    args = parser.parse_args(argv)

    root = Path(args.result_dir)
    golds: Dict[str, dict] = {}
    runs: Dict[str, Dict[str, dict]] = {}
    for path in sorted(root.glob(f"eval_*_{args.side}_preds.jsonl")):
        rows = {image_stem(r["image"]): r for r in load_jsonl(path)}
        labels = {s: r["gold"] for s, r in rows.items()}
        if golds and labels != golds:
            logger.error("%s chấm trên ảnh hoặc nhãn khác các file còn lại", path.name)
            return 1
        golds = labels
        runs[path.name[len("eval_"):-len(f"_{args.side}_preds.jsonl")]] = {
            s: r.get("pred") or {} for s, r in rows.items()}
    if not runs:
        logger.error("Không có eval_*_%s_preds.jsonl trong %s", args.side, root)
        return 1
    if args.real_only:
        golds = real_images(golds, args.side, Path(args.provenance or root / f"provenance_{args.side}.json"))
        if not golds:
            logger.error("Không có ảnh thật nào trong tập này")
            return 1

    order = sorted(runs, key=lambda n: -field_accuracy(runs[n], golds))
    has_authority = any("noi_cap" in g for g in golds.values())
    plain_golds = {s: without_marks(g) for s, g in golds.items()}
    lines = [
        f"# Phân tích lỗi: {'mặt trước' if args.side == 'front' else 'mặt sau'}", "",
        f"{len(golds)} ảnh{' chụp thẻ thật' if args.real_only else ''}, tập test chia theo ảnh, một seed.", "",
        "| Lần chạy | FA bỏ `mat_the` | Không xét dấu |" + (" Bỏ thêm `noi_cap` |" if has_authority else ""),
        "|" + "---|" * (4 if has_authority else 3),
    ]
    for name in order:
        plain = {s: without_marks(runs[name][s]) for s in golds}
        line = f"| {name} | {field_accuracy(runs[name], golds):.2%} | {field_accuracy(plain, plain_golds):.2%} |"
        if has_authority:
            line += f" {field_accuracy(runs[name], golds, ('noi_cap',)):.2%} |"
        lines.append(line)
    lines += ["", "## Phân loại lỗi", "",
              *errors_to_markdown([(n, mean_errors([runs[n]], golds)) for n in order]),
              "## Nhãn nghi sai", "",
              *suspects_to_markdown(label_suspects({n: [runs[n]] for n in order if n.endswith("_ft")}, golds))]
    out = Path(args.out or root / f"error_report_{args.side}{'_real' if args.real_only else ''}.md")
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    logger.info("Đã phân tích %d lần chạy trên %d ảnh → %s", len(runs), len(golds), out)
    return 0


if __name__ == "__main__":
    from src.utils.console import force_utf8_output

    force_utf8_output()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    raise SystemExit(main())
