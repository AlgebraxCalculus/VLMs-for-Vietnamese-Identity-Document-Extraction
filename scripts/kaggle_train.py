"""Train and evaluate one run on Kaggle, continuing where an earlier session stopped.

    python scripts/kaggle_train.py --model_key internvl --side Front --seed 42 \\
        --epochs 3 --deadline 1767000000

Inputs under /kaggle/input: the private dataset made by cloud_sync.push and, to continue a
run, the output of an earlier version of the notebook. Outputs keep the folder layout used
on Drive. When the deadline comes the run stops with exit code 0, so that Kaggle saves its
checkpoints and the next session can take over.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator, List, Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.data_pipeline.card_split import load_jsonl  # noqa: E402

logger = logging.getLogger(__name__)

MARKER = "kaggle_export.json"
IMAGE_FOLDERS = {"Front", "Back", "aug_card"}


def find_dirs(root: Path, wanted: str) -> Iterator[Path]:
    """Folders under `root` holding `wanted`; image folders are not walked."""
    for folder, subdirs, files in os.walk(root):
        if wanted in files or wanted in subdirs:
            yield Path(folder)
        subdirs[:] = [d for d in subdirs if d not in IMAGE_FOLDERS]


def find_dataset(input_root: Path, side: str) -> Path:
    found = list(find_dirs(input_root, MARKER))
    if len(found) != 1:
        raise SystemExit(f"Cần gắn đúng một dataset có {MARKER}, đang thấy {len(found)}")
    info = json.loads((found[0] / MARKER).read_text(encoding="utf-8"))
    if not info["sides"][side]["ready_to_train"]:
        raise SystemExit(f"Dataset chưa có tập chia theo thẻ cho {side}. Chạy mục 1, 2 và 4 của notebook 02 "
                         f"trên Colab (không cần GPU), rồi đồng bộ lại bằng notebook 07.")
    return found[0]


def localize(dataset: Path, side: str, work: Path) -> Path:
    """One flat folder of links plus splits that name images only, as notebook 02 builds
    them: the same bytes, so a checkpoint can move between Colab and Kaggle."""
    images = work / "images"
    images.mkdir(parents=True, exist_ok=True)
    folders = [dataset / side, dataset / "aug_card" / side]
    for split in ("train", "val", "test"):
        rows = load_jsonl(dataset / "dataset_card" / side / f"{split}.jsonl")
        with open(work / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                name = Path(row["image"].replace("\\", "/")).name
                source = next((d / name for d in folders if (d / name).exists()), None)
                if source is None:
                    raise SystemExit(f"{split}.jsonl có ảnh không nằm trong dataset")
                if not (images / name).exists():
                    try:
                        os.symlink(source, images / name)
                    except OSError:  # no symlink right, e.g. Windows
                        shutil.copyfile(source, images / name)
                row["image"] = name
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return images


def last_step(run: Path) -> int:
    steps = [int(p.name.split("-")[-1]) for p in run.glob("checkpoint-*")
             if p.name.split("-")[-1].isdigit()]
    return max(steps, default=-1)


def restore(input_root: Path, out: Path, name: str) -> None:
    """Bring back the furthest copy of `name` among the attached notebook outputs."""
    if (out / name).exists():
        return
    copies = [d / name for d in find_dirs(input_root, name.split("/")[0]) if (d / name).is_dir()]
    if copies:
        best = max(copies, key=lambda p: ((p / "vlm_meta.json").exists(), last_step(p)))
        shutil.copytree(best, out / name)
        logger.info("Lấy lại %s từ phiên trước", name)


def restore_reports(input_root: Path, results: Path, model_key: str) -> None:
    """File by file: runs of other models write to the same folder at the same time."""
    seed_dir, side = results.parent.name, results.name
    for parent in find_dirs(input_root, "result_card"):
        for path in (parent / "result_card" / seed_dir / side).glob(f"eval_{model_key}_*"):
            if not (results / path.name).exists():
                shutil.copyfile(path, results / path.name)


def run_until(cmd: List[str], deadline: float) -> bool:
    """False when stopped by the deadline; a real failure raises."""
    left = deadline - time.time()
    if left <= 0:
        return False
    try:
        subprocess.run([sys.executable, *cmd], cwd=REPO, check=True, timeout=left)
        return True
    except subprocess.TimeoutExpired:
        return False


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train + chấm một run trên Kaggle")
    p.add_argument("--model_key", required=True)
    p.add_argument("--side", required=True, choices=("Front", "Back"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=float, required=True)
    p.add_argument("--deadline", type=float, required=True, help="Giờ dừng, tính theo time.time()")
    p.add_argument("--model_dir", required=True, help="Thư mục base model đã tải")
    p.add_argument("--zero_shot", action="store_true", help="Chấm thêm bản zero-shot")
    p.add_argument("--save_steps", type=int, default=50)
    p.add_argument("--compute_dtype", default="bfloat16", choices=("float16", "bfloat16"))
    p.add_argument("--input_root", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--out", type=Path, default=Path("/kaggle/working/Data"))
    p.add_argument("--work", type=Path, default=Path("/tmp/cccd"))
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    side = args.side.lower()
    dataset = find_dataset(args.input_root, args.side)
    work = args.work / f"{args.model_key}_{side}_{args.seed}"
    images = localize(dataset, args.side, work)

    run_name = f"checkpoints_card/seed{args.seed}/{args.model_key}-cccd-lora-{side}"
    restore(args.input_root, args.out, run_name)
    run, results = args.out / run_name, args.out / f"result_card/seed{args.seed}/{side}"
    results.mkdir(parents=True, exist_ok=True)
    restore_reports(args.input_root, results, args.model_key)

    trained = run_until([
        "scripts/train.py", "--train_jsonl", str(work / "train.jsonl"), "--val_jsonl", str(work / "val.jsonl"),
        "--image_root", str(images), "--output_dir", str(run),
        "--model_name", args.model_dir, "--model_key", args.model_key,
        "--epochs", str(args.epochs), "--batch_size", "1", "--grad_accum", "8", "--lr", "1e-4",
        "--compute_dtype", args.compute_dtype, "--lora_r", "16", "--lora_alpha", "32",
        "--seed", str(args.seed), "--save_steps", str(args.save_steps),
    ], args.deadline)
    if not trained:
        logger.warning("HẾT GIỜ khi đang train, dừng ở bước %d. Gắn output của phiên này vào phiên "
                       "sau để chạy tiếp.", max(last_step(run), 0))
        return 0
    for checkpoint in run.glob("checkpoint-*"):  # only needed to resume; the adapter is saved
        shutil.rmtree(checkpoint)

    modes = [("ft", ["--adapter_dir", str(run)])] + ([("zeroshot", ["--zero_shot"])] if args.zero_shot else [])
    for mode, extra in modes:
        report = results / f"eval_{args.model_key}_{mode}_{side}.json"
        if report.exists() and report.with_name(f"{report.stem}_preds.jsonl").exists():
            logger.info("Đã có %s", report.name)
            continue
        if not run_until([
            "scripts/evaluate.py", "--test_jsonl", str(work / "test.jsonl"), "--base_model", args.model_dir,
            "--model_key", args.model_key, "--image_root", str(images), "--report_path", str(report),
            "--compute_dtype", args.compute_dtype, *extra,
        ], args.deadline):
            logger.warning("HẾT GIỜ khi đang chấm %s, phiên sau chấm lại phần này.", report.name)
            return 0
    logger.info("XONG %s / %s / seed %d", args.model_key, args.side, args.seed)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    raise SystemExit(main())
