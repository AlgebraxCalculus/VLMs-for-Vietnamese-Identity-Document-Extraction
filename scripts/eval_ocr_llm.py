"""Score OCR followed by a text-only LLM: the stronger OCR baseline.

The OCR lines come from the cache eval_baseline.py wrote, so this script needs no Paddle and
runs in the environment of the VLMs. The LLM replaces the rule-based parser: it gets the same
instructions as the VLMs, and the text instead of the photo. Nothing is trained, and the
prompt was written without looking at test results.

    python scripts/eval_ocr_llm.py --test_jsonl ... \\
        --ocr_cache result_card/baseline/front/eval_paddle_vietocr_front_ocr.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines.ocr_engines import OcrLine, group_rows, row_text  # noqa: E402
from src.data_pipeline.card_split import image_stem, load_jsonl  # noqa: E402
from src.models.vlm_registry import build_gen_kwargs  # noqa: E402
from src.utils.cccd_schema import OCR_SYSTEM_PROMPT, build_ocr_prompt, infer_side_from_filename  # noqa: E402
from src.utils.metrics import evaluate, safe_parse  # noqa: E402
from src.utils.run_info import environment, snapshot_revision, timing  # noqa: E402

logger = logging.getLogger(__name__)


def ocr_rows(record: dict) -> List[str]:
    return [row_text(row) for row in group_rows([OcrLine.from_dict(x) for x in record["lines"]])]


def load_llm(name: str):
    """(generate(system, user) -> (text, new tokens), revision). 4-bit, like the VLMs."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.models.lora_setup import build_bnb_config

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, quantization_config=build_bnb_config(torch.bfloat16),
        device_map="auto", torch_dtype=torch.bfloat16,
    ).eval()
    torch.cuda.reset_peak_memory_stats()

    def generate(system: str, user: str, max_new_tokens: int):
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, **build_gen_kwargs(max_new_tokens))
        torch.cuda.synchronize()
        new = out[0][inputs.input_ids.shape[1]:]
        return tokenizer.decode(new, skip_special_tokens=True), int(new.shape[0])

    return generate, snapshot_revision(name) or getattr(model.config, "_commit_hash", None)


def peak_vram_mb() -> Optional[float]:
    import torch

    return round(torch.cuda.max_memory_allocated() / 1024**2, 1) if torch.cuda.is_available() else None


def run(records: List[dict], cache: Dict[str, dict], generate, max_new_tokens: int) -> List[dict]:
    """One row per test image; `llm_ms` covers prompt, generation and parsing."""
    rows = []
    for record in tqdm(records, desc="Đánh giá", unit="ảnh"):
        ocr = cache[image_stem(record["image"])]
        started = time.perf_counter()
        prompt = build_ocr_prompt(infer_side_from_filename(record["image"]), ocr_rows(ocr))
        raw, n_tokens = generate(OCR_SYSTEM_PROMPT, prompt, max_new_tokens)
        pred = safe_parse(raw)
        rows.append({
            "image": record["image"], "pred": pred,
            "gold": safe_parse(record["conversations"][1]["value"]),
            "raw": raw, "n_new_tokens": n_tokens,
            "llm_ms": round((time.perf_counter() - started) * 1000, 1), "ocr_ms": ocr.get("ms"),
        })
    return rows


def build_report(rows: List[dict], ocr_report: dict, key: str, llm: str, revision: Optional[str],
                 max_new_tokens: int) -> dict:
    source = ocr_report.get("run", {})
    here, ocr_env = environment(), source.get("environment", {})
    report = evaluate([r["pred"] for r in rows], [r["gold"] for r in rows]).as_dict()
    report["run"] = {
        "model_key": key,
        "model_id": f"{source.get('model_id', '?')} + {llm.rstrip('/').split('/')[-1]}",
        "family": "ocr_llm",
        "mode": "ocr_llm",
        "adapter_dir": None,
        "image_max_side": source.get("image_max_side"),
        "det_limit_side_len": source.get("det_limit_side_len"),
        "canonicalize": False,
        "max_new_tokens": max_new_tokens,
        "decoding": "greedy (do_sample=False, num_beams=1)",
        "llm": llm,
        "model_revision": revision,
        "engine_config": source.get("engine_config"),
        "environment": here,
        "ocr_environment": ocr_env,
    }
    report["json_parse_rate"] = round(sum(bool(r["pred"]) for r in rows) / len(rows), 4)
    report["n_errors"] = 0
    report["latency_ms"] = timing([r["llm_ms"] for r in rows])
    # The two halves add up only when both were timed, and on the same kind of GPU.
    if all(r["ocr_ms"] for r in rows) and ocr_env.get("gpu") == here["gpu"]:
        report["e2e_latency_ms"] = timing([r["ocr_ms"] + r["llm_ms"] for r in rows])
    else:
        report["latency_note"] = ("latency_ms chỉ gồm phần LLM: OCR chưa đo thời gian từng ảnh, hoặc đo trên GPU khác "
                                  f"({ocr_env.get('gpu')} so với {here['gpu']})")
    report["peak_vram_mb"] = peak_vram_mb()
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Đánh giá OCR + LLM điền trường")
    parser.add_argument("--test_jsonl", required=True)
    parser.add_argument("--ocr_cache", required=True, help="eval_<engine>_<side>_ocr.jsonl của eval_baseline.py")
    parser.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct", help="Tên trên Hugging Face hoặc thư mục")
    parser.add_argument("--report_path", default=None, help="Mặc định cạnh cache: eval_<engine>_llm_<side>.json")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="Chỉ chạy N ảnh đầu, ghi ra file *_try")
    args = parser.parse_args(argv)

    cache_path = Path(args.ocr_cache)
    engine, side = cache_path.name.removeprefix("eval_").removesuffix("_ocr.jsonl").rsplit("_", 1)
    key = f"{engine}_llm"
    ocr_report = json.loads(cache_path.with_name(f"eval_{engine}_{side}.json").read_text(encoding="utf-8"))
    cache = {image_stem(r["image"]): r for r in load_jsonl(cache_path)}
    records = load_jsonl(Path(args.test_jsonl))
    missing = [r["image"] for r in records if image_stem(r["image"]) not in cache]
    if missing or not records:
        logger.error("Cache OCR thiếu %d/%d ảnh test (vd %s). Chạy lại eval_baseline.py",
                     len(missing), len(records), missing[:1])
        return 1
    if args.limit:
        records = records[:args.limit]

    generate, revision = load_llm(args.llm)
    # The first call pays for CUDA start-up, as the warm-up of the OCR engines does.
    generate(OCR_SYSTEM_PROMPT, "{}", 4)
    rows = run(records, cache, generate, args.max_new_tokens)
    report = build_report(rows, ocr_report, key, args.llm, revision, args.max_new_tokens)

    path = Path(args.report_path or cache_path.with_name(f"eval_{key}_{side}.json"))
    if args.limit:
        path = path.with_name(f"{path.stem}_try.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(f"{path.stem}_preds.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("FA=%.4f | parse=%.1f%% | LLM p50=%.0f ms → %s", report["field_accuracy"],
                100 * report["json_parse_rate"], report["latency_ms"]["p50"], path)
    return 0


if __name__ == "__main__":
    from src.utils.console import force_utf8_output

    force_utf8_output()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    raise SystemExit(main())
