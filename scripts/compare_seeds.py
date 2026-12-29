"""Merge the runs of every seed on the card-level test set into one table.

    {result_root}/seed{N}/{side}/eval_*.json    VLMs, notebook 03
    {result_root}/baseline/{side}/eval_*.json   OCR baselines, notebook 06

Scores are recomputed from the saved predictions against the current test labels, so a
label fix needs no new inference. A run on any other set of images is left out and named.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import sys
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_pipeline.card_split import image_stem, load_jsonl, load_manifest  # noqa: E402
from src.utils.card_stats import (  # noqa: E402
    bootstrap_ci, card_draws, card_scores, holm, seed_spread, sign_flip_p,
)
from src.utils.cccd_schema import SIDE_FIELD, CardSide, infer_side_from_filename  # noqa: E402
from src.utils.error_analysis import (  # noqa: E402
    errors_to_markdown, label_suspects, mean_errors, suspects_to_markdown, without_marks,
)
from src.utils.metrics import evaluate, safe_parse  # noqa: E402

logger = logging.getLogger(__name__)

FINE_TUNED, ZERO_SHOT, BASELINE = "fine_tuned", "zero_shot", "rule_based"
RunKey = Tuple[str, str]  # (model_key, mode)
AUTHORITY_FIELD = "noi_cap"  # one constant string on the back side: it lifts every average


class CompareError(RuntimeError):
    """The test set itself is not usable, so no table may be written."""


def load_test_set(test_jsonl: Path, manifest: dict, side: str) -> Tuple[Dict[str, dict], Dict[str, str]]:
    """({stem: gold}, {stem: card}); the file must be exactly the manifest's test split."""
    golds = {
        image_stem(r["image"]): safe_parse(r["conversations"][1]["value"])
        for r in load_jsonl(test_jsonl)
    }
    images = manifest["images"]
    wanted = CardSide.FRONT if side == "front" else CardSide.BACK
    expected = {
        stem for stem, row in images.items()
        if row["split"] == "test" and infer_side_from_filename(stem) == wanted
    }
    if not golds or golds.keys() != expected:
        raise CompareError(
            f"{test_jsonl} có {len(golds)} ảnh, lệch {len(golds.keys() ^ expected)} ảnh so với "
            f"tập test mặt {side} trong manifest ({len(expected)} ảnh). Chạy lại prepare_dataset "
            f"với --split_manifest."
        )
    card_of = {stem: images[stem]["card"] for stem in golds}
    elsewhere = {row["card"] for row in images.values() if row["split"] != "test"}
    if shared := elsewhere & set(card_of.values()):
        raise CompareError(f"{len(shared)} thẻ của tập test còn nằm trong train hoặc val")
    return golds, card_of


def collect_runs(root: Path, side: str, golds: Dict[str, dict]) -> Tuple[Dict[RunKey, Dict[int, dict]], List[str]]:
    """({(model, mode): {seed: run}}, reasons for every run left out or doubted)."""
    runs: Dict[RunKey, Dict[int, dict]] = {}
    notes: List[str] = []
    folders = [(int(m.group(1)), p / side) for p in sorted(root.glob("seed*"))
               if (m := re.fullmatch(r"seed(\d+)", p.name))]
    folders.append((0, root / "baseline" / side))

    for seed, folder in folders:
        for pred_path in sorted(folder.glob("eval_*_preds.jsonl")):
            name = f"{folder.parent.name}/{side}/{pred_path.name}"
            report_path = pred_path.with_name(pred_path.name.replace("_preds.jsonl", ".json"))
            if not report_path.exists():
                notes.append(f"Bỏ {name}: không có report đi kèm")
                continue
            with open(report_path, "r", encoding="utf-8") as f:
                report = json.load(f)
            info = report.get("run", {})
            rows = load_jsonl(pred_path)
            preds = {image_stem(r["image"]): r.get("pred") or {} for r in rows}
            if len(rows) != len(preds) or preds.keys() != golds.keys():
                notes.append(f"Bỏ {name}: chấm trên {len(rows)} ảnh, không trùng tập test hiện tại "
                             f"(lệch {len(preds.keys() ^ golds.keys())} ảnh)")
                continue
            mode, trained = info.get("mode"), info.get("train_seed")
            if mode not in (FINE_TUNED, ZERO_SHOT, BASELINE):
                notes.append(f"Bỏ {name}: không rõ chế độ chạy ({mode})")
                continue
            if mode == FINE_TUNED and trained is not None and int(trained) != seed:
                notes.append(f"Bỏ {name}: adapter được train với seed {trained}")
                continue
            if mode == BASELINE and (info.get("canonicalize") or not info.get("image_max_side")):
                notes.append(f"Bỏ {name}: đây là ablation, không phải kết quả chính")
                continue
            if report.get("n_errors"):
                notes.append(f"{name}: {report['n_errors']} ảnh bị lỗi khi chạy và tính là sai")

            slot = runs.setdefault((info.get("model_key", pred_path.stem), mode), {})
            # Greedy decoding without an adapter does not depend on the training seed:
            # notebook 03 copies the same result into every seed folder.
            if mode != FINE_TUNED and slot:
                if next(iter(slot.values()))["preds"] != preds:
                    notes.append(f"Bỏ {name}: khác bản {mode} đã đọc trước đó của cùng model")
                continue
            slot[seed] = {"preds": preds, "report": report}
    return runs, notes


def _mean(values: List[Optional[float]]) -> Optional[float]:
    known = [v for v in values if v is not None]
    return statistics.fmean(known) if known else None


def compare(
    runs: Dict[RunKey, Dict[int, dict]],
    golds: Dict[str, dict],
    card_of: Dict[str, str],
    n_boot: int,
    seed: int,
) -> dict:
    stems = sorted(golds)
    gold_list = [golds[s] for s in stems]
    draws = card_draws(len(set(card_of.values())), n_boot, seed)
    plain_golds = {s: without_marks(g) for s, g in golds.items()}
    has_authority = any(AUTHORITY_FIELD in g for g in gold_list)

    table: Dict[RunKey, dict] = {}
    correct: Dict[RunKey, "object"] = {}
    total = None
    for key in sorted(runs):
        by_seed = runs[key]
        scored = [card_scores(run["preds"], golds, card_of) for run in by_seed.values()]
        content = [card_scores(run["preds"], golds, card_of, (SIDE_FIELD,)) for run in by_seed.values()]
        plain = [card_scores({s: without_marks(p) for s, p in run["preds"].items()},
                             plain_golds, card_of, (SIDE_FIELD,)) for run in by_seed.values()]
        total = scored[0][1]
        correct[key] = sum(c for c, _ in scored) / len(scored)
        full = [evaluate([run["preds"][s] for s in stems], gold_list) for run in by_seed.values()]
        reports = [run["report"] for run in by_seed.values()]
        fa = [r.field_accuracy for r in full]
        table[key] = {
            "model_key": key[0],
            "model_id": reports[0]["run"].get("model_id", key[0]),
            "mode": key[1],
            "seeds": sorted(by_seed) if key[1] == FINE_TUNED else [],
            "epochs": sorted({r["run"].get("train_epochs") for r in reports} - {None}),
            "fa": statistics.fmean(fa),
            "fa_by_seed": dict(zip(map(str, by_seed), fa)) if key[1] == FINE_TUNED else {},
            "fa_seed_sd": seed_spread(fa),
            "fa_ci": bootstrap_ci(correct[key], total, draws),
            "fa_content": statistics.fmean(c.sum() / t.sum() for c, t in content),
            "fa_content_no_marks": statistics.fmean(c.sum() / t.sum() for c, t in plain),
            "cer": statistics.fmean(r.cer for r in full),
            "f1": statistics.fmean(r.f1 for r in full),
            "per_field": {k: statistics.fmean(r.per_field_accuracy[k] for r in full)
                          for k in full[0].per_field_accuracy},
            "json_parse_rate": _mean([r.get("json_parse_rate") for r in reports]),
            "field_fill_rate": _mean([r.get("field_fill_rate") for r in reports]),
            "peak_vram_mb": _mean([r.get("peak_vram_mb") for r in reports]),
            "latency_p50_ms": _mean([(r.get("latency_ms") or {}).get("p50") for r in reports]),
        }

        if has_authority:
            parts = [card_scores(run["preds"], golds, card_of, (SIDE_FIELD, AUTHORITY_FIELD))
                     for run in by_seed.values()]
            hits, count = sum(c for c, _ in parts) / len(parts), parts[0][1]
            table[key]["fa_no_noi_cap"] = float(hits.sum() / count.sum())
            table[key]["fa_no_noi_cap_ci"] = bootstrap_ci(hits, count, draws)
        table[key]["errors"] = mean_errors([run["preds"] for run in by_seed.values()], golds)

    tuned = [k for k in table if k[1] == FINE_TUNED]
    rules = [k for k in table if k[1] == BASELINE]
    families = {
        "Giữa các VLM đã fine-tune": list(combinations(tuned, 2)),
        "Fine-tuned so với zero-shot": [(k, (k[0], ZERO_SHOT)) for k in tuned if (k[0], ZERO_SHOT) in table],
        "VLM fine-tuned so với OCR + luật": [(a, b) for a in tuned for b in rules],
        "Giữa hai pipeline OCR": list(combinations(rules, 2)),
    }
    tests: Dict[str, List[dict]] = {}
    for title, pairs in families.items():
        rows = []
        for a, b in pairs:
            diff = correct[a] - correct[b]
            rows.append({
                "a": "/".join(a), "b": "/".join(b),
                "diff": float(diff.sum() / total.sum()),
                "diff_ci": bootstrap_ci(diff, total, draws),
                "cards_a_better": int((diff > 1e-12).sum()),
                "cards_b_better": int((diff < -1e-12).sum()),
                "p": sign_flip_p(diff, n_boot, seed),
            })
        for row, p in zip(rows, holm([r["p"] for r in rows])):
            row["p_holm"] = p
        if rows:
            tests[title] = rows
    return {
        "n_images": len(golds), "n_cards": len(set(card_of.values())), "n_fields": int(total.sum()),
        "n_boot": n_boot, "seed": seed,
        "runs": {"/".join(k): v for k, v in table.items()}, "tests": tests,
        "label_suspects": label_suspects(
            {k[0]: [run["preds"] for run in runs[k].values()] for k in tuned}, golds),
    }


def find_gaps(result: dict, models: List[str], seeds: List[int]) -> List[str]:
    """What the table still needs before it supports a conclusion."""
    runs, gaps = result["runs"], []
    for model in models:
        done = set(runs.get(f"{model}/{FINE_TUNED}", {}).get("seeds", []))
        if missing := [s for s in seeds if s not in done]:
            gaps.append(f"{model}: thiếu bản fine-tuned seed {', '.join(map(str, missing))}")
        if f"{model}/{ZERO_SHOT}" not in runs:
            gaps.append(f"{model}: thiếu bản zero-shot")
    if not any(r["mode"] == BASELINE for r in runs.values()):
        gaps.append("Chưa có baseline OCR (notebook 06)")
    epochs = {name: r["epochs"] for name, r in runs.items() if r["epochs"]}
    if len({tuple(e) for e in epochs.values()}) > 1 or any(len(e) > 1 for e in epochs.values()):
        gaps.append(f"Số epoch không đều giữa các lần train: {epochs}")
    return gaps


def _pct(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.2%}"


def _p(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _points(value: float) -> str:
    return f"{100 * value:+.2f}"


def to_markdown(result: dict, side: str) -> str:
    runs = sorted(result["runs"].values(), key=lambda r: -r["fa"])
    lines = [
        f"# So sánh trên tập test chia theo thẻ: {'mặt trước' if side == 'front' else 'mặt sau'}", "",
        f"{result['n_images']} ảnh của {result['n_cards']} thẻ, không thẻ nào có trong train hoặc val.", "",
        "| Model | Chế độ | Seed | FA (CI 95%) | Độ lệch giữa seed | FA bỏ `mat_the` | CER | micro-F1 "
        "| JSON parse | VRAM (GB) | p50 (ms) |",
        "|" + "---|" * 11,
    ]
    for r in runs:
        lo, hi = r["fa_ci"]
        vram, p50 = r["peak_vram_mb"], r["latency_p50_ms"]
        lines.append(
            f"| {r['model_id']} | {r['mode']} | {', '.join(map(str, r['seeds'])) or '-'} | "
            f"{_pct(r['fa'])} [{_pct(lo)}, {_pct(hi)}] | "
            f"{'-' if r['fa_seed_sd'] is None else f'{100 * r['fa_seed_sd']:.2f} điểm'} | "
            f"{_pct(r['fa_content'])} | {r['cer']:.4f} | {_pct(r['f1'])} | {_pct(r['json_parse_rate'])} | "
            f"{'-' if vram is None else f'{vram / 1024:.1f}'} | {'-' if p50 is None else f'{p50:.0f}'} |"
        )
    lines += [
        "",
        f"> CI: bootstrap lấy lại mẫu theo thẻ, {result['n_boot']} lần, trên điểm trung bình các seed. "
        "CI chỉ phản ánh việc chọn thẻ vào tập test; dao động do train nằm ở cột độ lệch giữa seed.",
        "", "## FA trên các trường nội dung", "",
    ]
    authority = any("fa_no_noi_cap" in r for r in runs)
    lines += [
        "| Model | Chế độ | FA bỏ `mat_the` | Không xét dấu | Chênh do dấu |"
        + (" Bỏ thêm `noi_cap` (CI 95%) |" if authority else ""),
        "|" + "---|" * (6 if authority else 5),
    ]
    for r in runs:
        exact, plain = r["fa_content"], r["fa_content_no_marks"]
        line = f"| {r['model_id']} | {r['mode']} | {_pct(exact)} | {_pct(plain)} | {_points(plain - exact)} |"
        if authority:
            lo, hi = r["fa_no_noi_cap_ci"]
            line += f" {_pct(r['fa_no_noi_cap'])} [{_pct(lo)}, {_pct(hi)}] |"
        lines.append(line)
    lines += ["", "## Kiểm định từng cặp", ""]
    for title, rows in result["tests"].items():
        lines += [
            f"### {title}", "",
            "| A | B | A − B (điểm %) | CI 95% | Thẻ A hơn / B hơn | p | p (Holm) | Kết luận |",
            "|" + "---|" * 8,
        ]
        for t in rows:
            lo, hi = t["diff_ci"]
            verdict = ("chưa đủ bằng chứng" if t["p_holm"] >= 0.05
                       else "A tốt hơn" if t["diff"] > 0 else "B tốt hơn")
            lines.append(
                f"| {t['a']} | {t['b']} | {_points(t['diff'])} | [{_points(lo)}, {_points(hi)}] | "
                f"{t['cards_a_better']} / {t['cards_b_better']} | {_p(t['p'])} | {_p(t['p_holm'])} | {verdict} |"
            )
        lines.append("")
    lines += [
        "> p: hoán vị dấu theo thẻ (hai phía), hiệu chỉnh Holm trong từng nhóm so sánh.", "",
        "## FA theo từng trường", "",
        "| Trường | " + " | ".join(f"{r['model_key']} ({r['mode']})" for r in runs) + " |",
        "|" + "---|" * (len(runs) + 1),
    ]
    for field in runs[0]["per_field"]:
        lines.append(f"| `{field}` | " + " | ".join(_pct(r["per_field"].get(field)) for r in runs) + " |")
    lines += ["", "## Phân loại lỗi", "", "Số trường sai trong một lần chạy, trung bình các seed.", "",
              *errors_to_markdown([(f"{r['model_key']} ({r['mode']})", r["errors"]) for r in runs]),
              "## Nhãn nghi sai", "", *suspects_to_markdown(result["label_suspects"])]
    for title, items in (("Còn thiếu", result["gaps"]), ("Ghi chú khi đọc kết quả", result["notes"])):
        if items:
            lines += ["", f"## {title}", "", *(f"- {item}" for item in items)]
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gộp kết quả nhiều seed, thống kê theo thẻ")
    parser.add_argument("--result_root", required=True, help="Thư mục có seed*/ và baseline/")
    parser.add_argument("--side", required=True, choices=("front", "back"))
    parser.add_argument("--test_jsonl", required=True, help="test.jsonl của tập chia theo thẻ")
    parser.add_argument("--manifest", required=True, help="card_split.json")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--models", default="internvl,llama_vision,qwen")
    parser.add_argument("--seeds", default="42,43,44", help="Các seed cần có đủ")
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--stat_seed", type=int, default=42, help="Seed của bootstrap và hoán vị")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        golds, card_of = load_test_set(Path(args.test_jsonl), load_manifest(Path(args.manifest)), args.side)
    except CompareError as exc:
        logger.error("%s", exc)
        return 1
    runs, notes = collect_runs(Path(args.result_root), args.side, golds)
    for note in notes:
        logger.warning("%s", note)
    if not runs:
        logger.error("Không có kết quả nào chấm trên tập test này trong %s", args.result_root)
        return 1

    result = compare(runs, golds, card_of, args.n_boot, args.stat_seed)
    result["gaps"] = find_gaps(result, args.models.split(","), [int(s) for s in args.seeds.split(",")])
    result["notes"] = notes
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"comparison_{args.side}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / f"final_comparison_{args.side}.md").write_text(to_markdown(result, args.side), encoding="utf-8")
    for gap in result["gaps"]:
        logger.warning("Còn thiếu: %s", gap)
    logger.info("Đã gộp %d nhóm chạy trên %d ảnh / %d thẻ → %s",
                len(result["runs"]), result["n_images"], result["n_cards"], out)
    return 0


if __name__ == "__main__":
    from src.utils.console import force_utf8_output

    # Must run before basicConfig: logging handlers capture sys.stderr at that point.
    force_utf8_output()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    raise SystemExit(main())
