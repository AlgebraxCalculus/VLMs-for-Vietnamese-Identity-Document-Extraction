"""Merge the runs of every seed on the card-level test set into one table.

    {result_root}/seed{N}/{side}/eval_*.json    VLMs, notebook 03
    {result_root}/baseline/{side}/eval_*.json   OCR baselines, notebook 06

Scores are recomputed from the saved predictions against the current test labels, so a
label fix needs no new inference. A run on any other set of images is left out and named.
"""

from __future__ import annotations

import argparse
import csv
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
from src.data_pipeline.card_generation import GENERATIONS  # noqa: E402
from src.utils.card_stats import (  # noqa: E402
    bootstrap_ci, card_draws, card_scores, holm, seed_spread, sign_flip_p, whole_side_scores,
)
from src.utils.cccd_schema import SIDE_FIELD, CardSide, infer_side_from_filename  # noqa: E402
from src.utils.error_analysis import (  # noqa: E402
    errors_to_markdown, fields_to_review, keep_verdicts, label_suspects, mean_errors,
    suspects_to_markdown, verdicts_to_markdown, without_marks,
)
from src.utils.metrics import evaluate, safe_parse  # noqa: E402

logger = logging.getLogger(__name__)

FINE_TUNED, ZERO_SHOT, BASELINE, OCR_LLM = "fine_tuned", "zero_shot", "rule_based", "ocr_llm"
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
            if mode not in (FINE_TUNED, ZERO_SHOT, BASELINE, OCR_LLM):
                notes.append(f"Bỏ {name}: không rõ chế độ chạy ({mode})")
                continue
            if mode == FINE_TUNED and trained is not None and int(trained) != seed:
                notes.append(f"Bỏ {name}: adapter được train với seed {trained}")
                continue
            if mode in (BASELINE, OCR_LLM) and (info.get("canonicalize") or not info.get("image_max_side")):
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


def _short_name(model_id: str) -> str:
    """Reports of a local snapshot carry its whole path."""
    return model_id if " " in model_id else model_id.rstrip("/").split("/")[-1]


def _mean(values: List[Optional[float]]) -> Optional[float]:
    known = [v for v in values if v is not None]
    return statistics.fmean(known) if known else None


def _group_accuracy(
    by_seed: List[Dict[str, dict]], golds: Dict[str, dict], card_of: Dict[str, str], n_boot: int, seed: int,
) -> dict:
    """Content-field accuracy on part of the test photos, resampling the cards of that part."""
    scored = [card_scores(preds, golds, card_of, (SIDE_FIELD,)) for preds in by_seed]
    hits, total = sum(c for c, _ in scored) / len(scored), scored[0][1]
    return {"fa": float(hits.sum() / total.sum()),
            "ci": bootstrap_ci(hits, total, card_draws(len(total), n_boot, seed))}


def compare(
    runs: Dict[RunKey, Dict[int, dict]],
    golds: Dict[str, dict],
    card_of: Dict[str, str],
    n_boot: int,
    seed: int,
    margin: Optional[float] = None,
    generation: Optional[Dict[str, str]] = None,
) -> dict:
    """`margin`: largest loss of field accuracy, as a fraction, still called not inferior.
    `generation`: {stem: card generation}. Intervals and tests leave out `mat_the`."""
    stems = sorted(golds)
    gold_list = [golds[s] for s in stems]
    draws = card_draws(len(set(card_of.values())), n_boot, seed)
    plain_golds = {s: without_marks(g) for s, g in golds.items()}
    has_authority = any(AUTHORITY_FIELD in g for g in gold_list)

    table: Dict[RunKey, dict] = {}
    # Correct answers per card, averaged over seeds, for each measure compared in pairs.
    content_hits: Dict[RunKey, "object"] = {}
    whole_hits: Dict[RunKey, "object"] = {}
    core_hits: Dict[RunKey, "object"] = {}
    n_content = n_whole = n_core = None
    groups = {g: {s: golds[s] for s in stems if generation.get(s) == g} for g in GENERATIONS} if generation else {}
    for key in sorted(runs):
        by_seed = runs[key]
        content = [card_scores(run["preds"], golds, card_of, (SIDE_FIELD,)) for run in by_seed.values()]
        plain = [card_scores({s: without_marks(p) for s, p in run["preds"].items()},
                             plain_golds, card_of, (SIDE_FIELD,)) for run in by_seed.values()]
        whole = [whole_side_scores(run["preds"], golds, card_of, (SIDE_FIELD,)) for run in by_seed.values()]
        n_content, n_whole = content[0][1], whole[0][1]
        content_hits[key] = sum(c for c, _ in content) / len(content)
        whole_hits[key] = sum(c for c, _ in whole) / len(whole)
        full = [evaluate([run["preds"][s] for s in stems], gold_list) for run in by_seed.values()]
        reports = [run["report"] for run in by_seed.values()]
        by_seed_fa = [float(c.sum() / t.sum()) for c, t in content]
        table[key] = {
            "model_key": key[0],
            "model_id": _short_name(reports[0]["run"].get("model_id") or key[0]),
            "mode": key[1],
            "seeds": sorted(by_seed) if key[1] == FINE_TUNED else [],
            "epochs": sorted({r["run"].get("train_epochs") for r in reports} - {None}),
            "fa_with_side": statistics.fmean(r.field_accuracy for r in full),
            "fa_content": statistics.fmean(by_seed_fa),
            "fa_by_seed": dict(zip(map(str, by_seed), by_seed_fa)) if key[1] == FINE_TUNED else {},
            "fa_seed_sd": seed_spread(by_seed_fa),
            "fa_ci": bootstrap_ci(content_hits[key], n_content, draws),
            "whole_side": float(whole_hits[key].sum() / n_whole.sum()),
            "whole_side_ci": bootstrap_ci(whole_hits[key], n_whole, draws),
            "fa_content_no_marks": statistics.fmean(c.sum() / t.sum() for c, t in plain),
            "cer": statistics.fmean(r.cer for r in full),
            "f1": statistics.fmean(r.f1 for r in full),
            "per_field": {k: statistics.fmean(r.per_field_accuracy[k] for r in full)
                          for k in full[0].per_field_accuracy},
            "json_parse_rate": _mean([r.get("json_parse_rate") for r in reports]),
            "field_fill_rate": _mean([r.get("field_fill_rate") for r in reports]),
            "peak_vram_mb": _mean([r.get("peak_vram_mb") for r in reports]),
            "latency_p50_ms": _mean([(r.get("latency_ms") or {}).get("p50") for r in reports]),
            "e2e_p50_ms": _mean([(r.get("e2e_latency_ms") or {}).get("p50") for r in reports]),
            "image_tokens": next((r["image_tokens"] for r in reports if r.get("image_tokens")), None),
            "gpus": sorted({g for r in reports if (g := (r["run"].get("environment") or {}).get("gpu"))}),
            "detector_device": (reports[0]["run"].get("engine_config") or {}).get("det_device"),
            "revisions": sorted({r["run"].get("model_revision") for r in reports} - {None}),
        }
        for name, part in groups.items():
            if part:
                table[key].setdefault("by_generation", {})[name] = _group_accuracy(
                    [run["preds"] for run in by_seed.values()], part, card_of, n_boot, seed)

        if has_authority:
            parts = [card_scores(run["preds"], golds, card_of, (SIDE_FIELD, AUTHORITY_FIELD))
                     for run in by_seed.values()]
            core_hits[key], n_core = sum(c for c, _ in parts) / len(parts), parts[0][1]
            table[key]["fa_no_noi_cap"] = float(core_hits[key].sum() / n_core.sum())
            table[key]["fa_no_noi_cap_ci"] = bootstrap_ci(core_hits[key], n_core, draws)
        table[key]["errors"] = mean_errors([run["preds"] for run in by_seed.values()], golds)

    tuned = [k for k in table if k[1] == FINE_TUNED]
    rules = [k for k in table if k[1] == BASELINE]
    filled = [k for k in table if k[1] == OCR_LLM]
    families = {
        "Giữa các VLM đã fine-tune": list(combinations(tuned, 2)),
        "Fine-tuned so với zero-shot": [(k, (k[0], ZERO_SHOT)) for k in tuned if (k[0], ZERO_SHOT) in table],
        "VLM fine-tuned so với OCR + luật": [(a, b) for a in tuned for b in rules],
        "VLM fine-tuned so với OCR + LLM": [(a, b) for a in tuned for b in filled],
        "OCR + LLM so với OCR + luật": [(a, b) for a in filled for b in rules if a[0] == f"{b[0]}_llm"],
        "Giữa hai pipeline OCR": list(combinations(rules, 2)),
    }
    tests: Dict[str, List[dict]] = {}
    for title, pairs in families.items():
        rows = []
        for a, b in pairs:
            diff, whole = content_hits[a] - content_hits[b], whole_hits[a] - whole_hits[b]
            row = {
                "a": "/".join(a), "b": "/".join(b),
                "diff": float(diff.sum() / n_content.sum()),
                "diff_ci": bootstrap_ci(diff, n_content, draws),
                "whole_side_diff": float(whole.sum() / n_whole.sum()),
                "whole_side_diff_ci": bootstrap_ci(whole, n_whole, draws),
                "cards_a_better": int((diff > 1e-12).sum()),
                "cards_b_better": int((diff < -1e-12).sum()),
                "p": sign_flip_p(diff, n_boot, seed),
            }
            intervals = [row["diff_ci"]]
            if has_authority:
                core = core_hits[a] - core_hits[b]
                row["diff_no_noi_cap"] = float(core.sum() / n_core.sum())
                row["diff_no_noi_cap_ci"] = bootstrap_ci(core, n_core, draws)
                intervals.append(row["diff_no_noi_cap_ci"])
            if margin is not None:
                # The constant field shrinks every difference, so both measures must pass.
                row["a_not_inferior"] = all(lo > -margin for lo, _ in intervals)
                row["b_not_inferior"] = all(hi < margin for _, hi in intervals)
            rows.append(row)
        for row, p in zip(rows, holm([r["p"] for r in rows])):
            row["p_holm"] = p
        if rows:
            tests[title] = rows
    return {
        "n_images": len(golds), "n_cards": len(set(card_of.values())), "n_fields": int(n_content.sum()),
        "n_boot": n_boot, "seed": seed, "margin": margin,
        "generation_counts": {g: {"images": len(part), "cards": len({card_of[s] for s in part})}
                              for g, part in groups.items()},
        "generation_unknown": sum(s not in generation for s in stems) if generation else None,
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
    if not any(r["mode"] == OCR_LLM for r in runs.values()):
        gaps.append("Chưa có baseline OCR + LLM (notebook 09)")
    if result["margin"] is None:
        gaps.append("Chưa chốt biên không thua kém (--margin). Phải chọn trước khi xem kết quả")
    if not result["generation_counts"]:
        gaps.append("Chưa có thế hệ thẻ (--generations, notebook 06 mục 9)")
    elif result["generation_unknown"]:
        gaps.append(f"{result['generation_unknown']} ảnh test chưa rõ thế hệ thẻ")
    gpus = {name: r["gpus"] for name, r in runs.items() if r["gpus"]}
    if len({g for found in gpus.values() for g in found}) > 1:
        gaps.append(f"Độ trễ đo trên các GPU khác nhau, chưa so được với nhau: {gpus}")
    if unknown := [n for n, r in runs.items() if not r["gpus"]]:
        gaps.append(f"Không rõ GPU của: {', '.join(unknown)} (kết quả của code cũ)")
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


def _interval(value: float, ci: List[float]) -> str:
    return f"{_points(value)} [{_points(ci[0])}, {_points(ci[1])}]"


def _resources(runs: List[dict]) -> List[str]:
    lines = ["## Tài nguyên khi chạy", "",
             "| Model | Chế độ | GPU | p50 cả ảnh (ms) | p50 phần sinh chữ (ms) | VRAM (GiB) | Token ảnh p50 (min–max) | Phiên bản |",
             "|" + "---|" * 8]
    number = lambda v, scale=1, digits=0: "-" if v is None else f"{v / scale:.{digits}f}"
    for r in runs:
        tokens = r["image_tokens"]
        gpu = ", ".join(r["gpus"]) or "không rõ"
        if r["detector_device"]:
            gpu += f" (dò chữ: {r['detector_device']})"
        lines.append(
            f"| {r['model_id']} | {r['mode']} | {gpu} | {number(r['e2e_p50_ms'])} | {number(r['latency_p50_ms'])} | "
            f"{number(r['peak_vram_mb'], 1024, 2)} | "
            f"{'-' if not tokens else f'{tokens['p50']:.0f} ({tokens['min']}–{tokens['max']})'} | "
            f"{', '.join(v[:10] for v in r['revisions']) or '-'} |")
    return [*lines, "", "> \"Cả ảnh\" tính từ lúc ảnh đã nạp vào bộ nhớ đến khi có JSON, giống nhau cho VLM và OCR. "
            "Chỉ so độ trễ giữa các dòng cùng GPU.", ""]


def to_markdown(result: dict, side: str) -> str:
    runs = sorted(result["runs"].values(), key=lambda r: -r["fa_content"])
    lines = [
        f"# So sánh trên tập test chia theo thẻ: {'mặt trước' if side == 'front' else 'mặt sau'}", "",
        f"{result['n_images']} ảnh của {result['n_cards']} thẻ, không thẻ nào có trong train hoặc val.", "",
        "| Model | Chế độ | Seed | FA (CI 95%) | Độ lệch giữa seed | Đúng cả mặt thẻ (CI 95%) | FA gồm `mat_the` "
        "| CER | micro-F1 | JSON parse |",
        "|" + "---|" * 10,
    ]
    for r in runs:
        (lo, hi), (wlo, whi) = r["fa_ci"], r["whole_side_ci"]
        lines.append(
            f"| {r['model_id']} | {r['mode']} | {', '.join(map(str, r['seeds'])) or '-'} | "
            f"{_pct(r['fa_content'])} [{_pct(lo)}, {_pct(hi)}] | "
            f"{'-' if r['fa_seed_sd'] is None else f'{100 * r['fa_seed_sd']:.2f} điểm'} | "
            f"{_pct(r['whole_side'])} [{_pct(wlo)}, {_pct(whi)}] | {_pct(r['fa_with_side'])} | "
            f"{r['cer']:.4f} | {_pct(r['f1'])} | {_pct(r['json_parse_rate'])} |"
        )
    lines += [
        "",
        "> FA tính trên các trường nội dung, không gồm `mat_the`. CER và micro-F1 vẫn gồm trường này. "
        "\"Đúng cả mặt thẻ\" là tỷ lệ ảnh mà mọi trường nội dung đều đúng.",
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
    if result["generation_counts"]:
        names = [g for g, n in result["generation_counts"].items() if n["images"]]
        head = [f"{GENERATIONS[g]}: {result['generation_counts'][g]['images']} ảnh / "
                f"{result['generation_counts'][g]['cards']} thẻ" for g in names]
        lines += ["", "## FA theo thế hệ thẻ", "",
                  "| Model | Chế độ | " + " | ".join(head) + " |", "|" + "---|" * (len(names) + 2)]
        for r in runs:
            cells = [f"{_pct(r['by_generation'][g]['fa'])} [{_pct(r['by_generation'][g]['ci'][0])}, "
                     f"{_pct(r['by_generation'][g]['ci'][1])}]" for g in names]
            lines.append(f"| {r['model_id']} | {r['mode']} | " + " | ".join(cells) + " |")
        if result["generation_unknown"]:
            lines += ["", f"> {result['generation_unknown']} ảnh chưa rõ thế hệ không nằm trong bảng này."]
    margin = result["margin"]
    lines += ["", "## Kiểm định từng cặp", ""]
    for title, rows in result["tests"].items():
        lines += [
            f"### {title}", "",
            "| A | B | A − B (điểm %) | CI 95% |" + (" Bỏ `noi_cap` (CI 95%) |" if authority else "")
            + " Cả mặt thẻ (CI 95%) | Thẻ A hơn / B hơn | p | p (Holm) | Kết luận |"
            + ("" if margin is None else f" Biên {100 * margin:g} điểm |"),
            "|" + "---|" * (9 + authority + (margin is not None)),
        ]
        for t in rows:
            lo, hi = t["diff_ci"]
            verdict = ("chưa đủ bằng chứng" if t["p_holm"] >= 0.05
                       else "A tốt hơn" if t["diff"] > 0 else "B tốt hơn")
            line = f"| {t['a']} | {t['b']} | {_points(t['diff'])} | [{_points(lo)}, {_points(hi)}] | "
            if authority:
                line += _interval(t["diff_no_noi_cap"], t["diff_no_noi_cap_ci"]) + " | "
            line += (f"{_interval(t['whole_side_diff'], t['whole_side_diff_ci'])} | "
                     f"{t['cards_a_better']} / {t['cards_b_better']} | {_p(t['p'])} | {_p(t['p_holm'])} | {verdict} |")
            if margin is not None:
                line += {(True, True): " tương đương trong biên |", (True, False): " A không thua kém B |",
                         (False, True): " B không thua kém A |",
                         (False, False): " chưa kết luận được |"}[t["a_not_inferior"], t["b_not_inferior"]]
            lines.append(line)
        lines.append("")
    lines += [
        "> p: hoán vị dấu theo thẻ (hai phía), hiệu chỉnh Holm trong từng nhóm so sánh.",
        *([] if margin is None else [
            f"> Không thua kém: cả CI 95% của A − B nằm trên −{100 * margin:g} điểm"
            + (", kể cả khi bỏ `noi_cap`." if authority else ".") + " Biên phải được chốt trước khi có kết quả."]), "",
        *_resources(runs),
        "## FA theo từng trường", "",
        "| Trường | " + " | ".join(f"{r['model_key']} ({r['mode']})" for r in runs) + " |",
        "|" + "---|" * (len(runs) + 1),
    ]
    for field in runs[0]["per_field"]:
        lines.append(f"| `{field}` | " + " | ".join(_pct(r["per_field"].get(field)) for r in runs) + " |")
    lines += ["", "## Phân loại lỗi", "", "Số trường sai trong một lần chạy, trung bình các seed.", "",
              *errors_to_markdown([(f"{r['model_key']} ({r['mode']})", r["errors"]) for r in runs]),
              "## Người mở ảnh xác nhận", "", *verdicts_to_markdown(result["review"]),
              "## Nhãn nghi sai", "", *suspects_to_markdown(result["label_suspects"])]
    for title, items in (("Còn thiếu", result["gaps"]), ("Ghi chú khi đọc kết quả", result["notes"])):
        if items:
            lines += ["", f"## {title}", "", *(f"- {item}" for item in items)]
    return "\n".join(lines) + "\n"


REVIEW_COLUMNS = ("image", "field", "model", "kind", "label", "answer", "verdict")


def read_review(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_review(path: Path, rows: List[Dict[str, str]]) -> None:
    # The byte-order mark makes Excel read the file as UTF-8.
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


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
    parser.add_argument("--margin", type=float, default=None,
                        help="Biên không thua kém, tính bằng điểm %% FA (vd 3). Chốt trước khi có kết quả")
    parser.add_argument("--generations", default=None, help="card_generation.json, để tách FA theo thế hệ thẻ")
    args = parser.parse_args(argv)
    if args.margin is not None and args.margin <= 0:
        parser.error("--margin phải lớn hơn 0")
    return args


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

    generation = None
    if args.generations and Path(args.generations).exists():
        generation = json.loads(Path(args.generations).read_text(encoding="utf-8"))["images"]
    result = compare(runs, golds, card_of, args.n_boot, args.stat_seed,
                     None if args.margin is None else args.margin / 100, generation)
    result["gaps"] = find_gaps(result, args.models.split(","), [int(s) for s in args.seeds.split(",")])
    result["notes"] = notes
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Kept apart from the reports: it is the only file here that holds field values.
    review_path = out / f"review_{args.side}.csv"
    result["review"] = keep_verdicts(
        fields_to_review({k[0]: [run["preds"] for run in v.values()] for k, v in runs.items() if k[1] == FINE_TUNED},
                         golds),
        read_review(review_path))
    write_review(review_path, result["review"])
    markdown = to_markdown(result, args.side)
    result["review"] = [{k: r[k] for k in ("image", "field", "model", "kind", "verdict")} for r in result["review"]]
    (out / f"comparison_{args.side}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / f"final_comparison_{args.side}.md").write_text(markdown, encoding="utf-8")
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
