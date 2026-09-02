"""FastAPI service: upload a CCCD image, get the extracted JSON back.

Serves one model (`MODEL_KEY`) with both side adapters attached to a single
4-bit base; each request switches adapter by card side.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from fastapi import FastAPI, File, Query, UploadFile
from PIL import Image

from src.data_pipeline.auto_label import parse_json_safe
from src.models.vlm_registry import (
    VLMSpec,
    build_gen_kwargs,
    images_arg,
    load_processor,
    preprocess_image,
    resolve,
)
from src.utils.cccd_schema import SYSTEM_PROMPT, CardSide, build_user_prompt

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Empty: inferred from the adapter's vlm_meta.json or from BASE_MODEL.
MODEL_KEY = os.getenv("MODEL_KEY") or None
# Holds {model_key}-cccd-lora-{front,back}.
CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "checkpoints")
# Legacy single-adapter mode; the card side is inferred from the directory name.
ADAPTER_DIR = os.getenv("ADAPTER_DIR") or None
# Local base snapshot; empty means the spec's HF model_id.
BASE_MODEL = os.getenv("BASE_MODEL") or None
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "512"))
# Larger uploads are split into chunks so one client cannot OOM the server.
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "4"))
# Used when the side cannot be inferred; empty means the first available adapter.
DEFAULT_SIDE = os.getenv("DEFAULT_SIDE") or None

# Checkpoint directories use 'front'/'back', CardSide uses 'truoc'/'sau'.
SIDE_DIR_TOKEN: Dict[CardSide, str] = {CardSide.FRONT: "front", CardSide.BACK: "back"}

STATE: dict = {
    "model": None, "processor": None, "spec": None, "adapters": {}, "active": None,
}

# Must cover `set_adapter` as well as `generate`: endpoints run in FastAPI's
# threadpool and `set_adapter` mutates shared model state.
GPU_LOCK = threading.Lock()


def discover_adapters(
    model_key: Optional[str],
    checkpoint_dir: str,
    adapter_dir: Optional[str] = None,
) -> Dict[CardSide, Path]:
    """Find the adapter of each card side; a missing side is served as an error, not silently."""
    if adapter_dir:
        path = Path(adapter_dir)
        if not path.is_dir():
            logger.warning("Không thấy ADAPTER_DIR '%s'", adapter_dir)
            return {}
        name = path.name.lower()
        for side, token in SIDE_DIR_TOKEN.items():
            if name.endswith(f"-{token}") or f"-{token}-" in name:
                logger.info("ADAPTER_DIR '%s' → mặt %s", path.name, side.value)
                return {side: path}
        logger.warning(
            "Không suy được mặt thẻ từ tên '%s' → dùng adapter này cho MỌI mặt. "
            "Đặt CHECKPOINT_DIR + MODEL_KEY để server tự tìm đủ 2 mặt.", path.name,
        )
        return {CardSide.FRONT: path, CardSide.BACK: path}

    if not model_key:
        return {}
    root = Path(checkpoint_dir)
    found: Dict[CardSide, Path] = {}
    for side, token in SIDE_DIR_TOKEN.items():
        candidate = root / f"{model_key}-cccd-lora-{token}"
        if (candidate / "adapter_config.json").is_file():
            found[side] = candidate
        elif candidate.is_dir():
            logger.warning("'%s' không có adapter_config.json → bỏ qua", candidate)
    return found


def resolve_spec(
    model_key: Optional[str], base_model: Optional[str], adapters: Dict[CardSide, Path]
) -> VLMSpec:
    """Resolve the served spec: MODEL_KEY, then the adapter's vlm_meta.json, then BASE_MODEL."""
    trained_on = None
    for path in adapters.values():
        meta_path = path / "vlm_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            trained_on = meta.get("model_id")
            if not model_key and meta.get("model_key"):
                model_key = meta["model_key"]
            break

    spec = resolve(model_key or base_model or "qwen")
    if trained_on and base_model:
        # Compare families: BASE_MODEL is usually a local path, meta holds the HF id.
        try:
            if resolve(base_model).key != resolve(trained_on).key:
                logger.warning(
                    "⚠ BASE_MODEL='%s' khác họ với base lúc train ('%s') — gắn adapter "
                    "lên base khác họ sẽ cho output vô nghĩa.", base_model, trained_on,
                )
        except KeyError:
            logger.info("Không suy được họ model từ BASE_MODEL='%s' (bỏ qua kiểm tra)", base_model)
    return spec


def load_inference_model(
    base_model: Optional[str] = None,
    checkpoint_dir: Optional[str] = None,
    model_key: Optional[str] = None,
    adapter_dir: Optional[str] = None,
) -> Tuple[object, object]:
    """Load the 4-bit base once, attach every adapter found, and fill `STATE`."""
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    model_key = model_key or MODEL_KEY
    base_model = base_model or BASE_MODEL
    checkpoint_dir = checkpoint_dir if checkpoint_dir is not None else CHECKPOINT_DIR

    adapters = discover_adapters(model_key, checkpoint_dir, adapter_dir)
    spec = resolve_spec(model_key, base_model, adapters)
    base_source = base_model or spec.model_id
    STATE["spec"] = spec

    # bfloat16 matches training; switch to float16 on GPUs without bf16 support.
    compute_dtype = torch.bfloat16
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    logger.info("Loading base %s [%s] ở 4-bit...", base_source, spec.key)
    model = AutoModelForImageTextToText.from_pretrained(
        base_source,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=compute_dtype,
        trust_remote_code=True,
    )

    processor_src = base_source
    loaded: Dict[CardSide, str] = {}
    if adapters:
        from peft import PeftModel

        for index, (side, path) in enumerate(sorted(adapters.items(), key=lambda kv: kv[0].value)):
            name = side.value
            if index == 0:
                # First adapter wraps the base; later ones attach to the same model
                # so the 4-bit weights exist only once in VRAM.
                model = PeftModel.from_pretrained(model, str(path), adapter_name=name)
            else:
                model.load_adapter(str(path), adapter_name=name)
            loaded[side] = name
            logger.info("Gắn adapter mặt %s ← %s", side.value, path)
            processor_src = str(path)
        missing = [s.value for s in SIDE_DIR_TOKEN if s not in loaded]
        if missing:
            logger.warning(
                "Chưa có adapter cho mặt: %s → request cho mặt đó sẽ bị từ chối. "
                "Train ở notebook 02 với SIDE tương ứng để bổ sung.", ", ".join(missing),
            )
    else:
        logger.warning(
            "Không tìm thấy adapter nào (MODEL_KEY=%s, CHECKPOINT_DIR=%s) → chạy base "
            "thuần (zero-shot)", model_key, checkpoint_dir,
        )

    STATE["adapters"] = loaded
    STATE["active"] = None

    processor = load_processor(processor_src, spec)
    set_left_padding(processor)
    model.eval()
    logger.info(
        "✓ Model %s sẵn sàng phục vụ (adapter: %s)",
        spec.key, ", ".join(sorted(loaded)) or "không có",
    )
    return model, processor


def unload_model() -> None:
    """Free VRAM, needed when benchmarking several models in one process."""
    import gc

    for key in ("model", "processor"):
        STATE[key] = None
    STATE["adapters"] = {}
    STATE["active"] = None
    STATE["spec"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def set_left_padding(processor) -> None:
    """Inference needs left padding; right padding puts pad tokens before generation starts."""
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        logger.warning("Processor không có .tokenizer → không đặt được left padding")
        return
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    logger.info("Inference dùng padding_side='left' (train dùng 'right')")


def available_sides() -> List[CardSide]:
    return sorted(STATE["adapters"], key=lambda s: s.value)


def serving_side(side: CardSide) -> Optional[CardSide]:
    """Map a requested side to one that can actually run; None if no adapter covers it."""
    sides = available_sides()
    if not STATE["adapters"]:
        return side  # plain base: the prompt still follows the side
    if side in STATE["adapters"]:
        return side
    if side == CardSide.UNKNOWN:
        if DEFAULT_SIDE:
            for candidate in sides:
                if candidate.value == DEFAULT_SIDE:
                    return candidate
        return sides[0] if sides else None
    return None


def select_adapter(side: CardSide) -> None:
    """Activate the adapter for this side. Must be called while holding `GPU_LOCK`."""
    name = STATE["adapters"].get(side)
    if name is None or STATE["active"] == name:
        return
    STATE["model"].set_adapter(name)
    STATE["active"] = name


def build_messages(image: Image.Image, side: CardSide) -> list:
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": build_user_prompt(side)},
            ],
        },
    ]


# Old name kept for external importers.
build_batch_messages = build_messages


@torch.no_grad()
def run_inference_batch(
    images: Sequence[Image.Image],
    sides: Sequence[CardSide],
    max_batch: Optional[int] = None,
) -> List[str]:
    """Run N images in batches, returning raw text in the input order."""
    if len(images) != len(sides):
        raise ValueError(f"len(images)={len(images)} != len(sides)={len(sides)}")
    if not images:
        return []

    model, processor, spec = STATE["model"], STATE["processor"], STATE["spec"]
    gen_kwargs = build_gen_kwargs(MAX_NEW_TOKENS)
    chunk_size = max_batch or MAX_BATCH_SIZE
    outputs: List[str] = [""] * len(images)

    # Grouped by side: each side uses a different adapter, so they cannot share a generate call.
    groups: Dict[CardSide, List[int]] = {}
    for index, side in enumerate(sides):
        groups.setdefault(side, []).append(index)

    for side, indices in groups.items():
        for start in range(0, len(indices), chunk_size):
            slots = indices[start : start + chunk_size]
            chunk_images = [images[i] for i in slots]

            # Same resize as training; changing it here alone breaks the model.
            for image in chunk_images:
                preprocess_image(image, spec)

            texts = [
                processor.apply_chat_template(
                    build_messages(img, side), tokenize=False, add_generation_prompt=True
                )
                for img in chunk_images
            ]
            inputs = processor(
                text=texts,
                images=images_arg(chunk_images, spec),
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with GPU_LOCK:
                select_adapter(side)
                output_ids = model.generate(**inputs, **gen_kwargs)
            # Left padding makes every prompt in the batch the same length.
            generated = output_ids[:, inputs["input_ids"].shape[1] :]
            decoded = processor.batch_decode(generated, skip_special_tokens=True)
            for slot, text in zip(slots, decoded):
                outputs[slot] = text.strip()

    return outputs


def run_inference(image: Image.Image, side: CardSide) -> str:
    return run_inference_batch([image], [side])[0]


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["model"], STATE["processor"] = load_inference_model(
        BASE_MODEL, CHECKPOINT_DIR, MODEL_KEY, ADAPTER_DIR
    )
    yield
    unload_model()


app = FastAPI(title="CCCD Extraction API", version="2.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    spec = STATE["spec"]
    return {
        "status": "ok",
        "model_loaded": STATE["model"] is not None,
        "model_key": spec.key if spec else None,
        "model_id": spec.model_id if spec else None,
        "params_b": spec.params_b if spec else None,
        "sides": [side.value for side in available_sides()],
        "max_batch_size": MAX_BATCH_SIZE,
    }


def decide_side(side: str, filename: Optional[str]) -> CardSide:
    if side == CardSide.FRONT.value:
        return CardSide.FRONT
    if side == CardSide.BACK.value:
        return CardSide.BACK
    from src.utils.cccd_schema import infer_side_from_filename

    return infer_side_from_filename(filename or "")


def resolve_or_error(side: str, filename: Optional[str]) -> Tuple[Optional[CardSide], Optional[str]]:
    requested = decide_side(side, filename)
    effective = serving_side(requested)
    if effective is None:
        have = [s.value for s in available_sides()] or ["(không có adapter nào)"]
        return None, (
            f"Model '{STATE['spec'].key}' chưa có adapter cho mặt '{requested.value}'. "
            f"Đang có: {', '.join(have)}."
        )
    return effective, None


def decode_upload(file: UploadFile) -> Tuple[Optional[Image.Image], Optional[str]]:
    # Read synchronously via `.file`: the endpoints are `def`, so there is no event loop here.
    try:
        return Image.open(io.BytesIO(file.file.read())).convert("RGB"), None
    except Exception as exc:  # noqa: BLE001
        return None, f"Không đọc được ảnh: {exc}"


def build_result(filename: Optional[str], card_side: CardSide, raw: str) -> dict:
    parsed = parse_json_safe(raw)
    if parsed is not None and card_side != CardSide.UNKNOWN:
        parsed.setdefault("mat_the", card_side.value)
    return {
        "filename": filename,
        "side": card_side.value,
        "parse_ok": parsed is not None,
        "data": parsed if parsed is not None else None,
        "raw": raw if parsed is None else None,
    }


# `def`, not `async def`: generate blocks, so FastAPI must run this in a threadpool
# or a single request would stall the whole event loop.
@app.post("/extract-cccd/")
def extract_cccd(
    file: UploadFile = File(..., description="Ảnh CCCD (jpg/png)"),
    side: str = Query("auto", description="truoc | sau | auto (suy từ tên file)"),
) -> dict:
    image, error = decode_upload(file)
    if image is None:
        return {"filename": file.filename, "error": error}

    card_side, error = resolve_or_error(side, file.filename)
    if card_side is None:
        return {"filename": file.filename, "error": error}

    try:
        t0 = time.perf_counter()
        raw = run_inference(image, card_side)
        result = build_result(file.filename, card_side, raw)
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return result
    except Exception as exc:  # noqa: BLE001
        logger.exception("Lỗi inference")
        return {"filename": file.filename, "error": str(exc)}


@app.post("/extract-cccd/batch")
def extract_cccd_batch(
    files: List[UploadFile] = File(..., description="Nhiều ảnh CCCD (jpg/png)"),
    side: str = Query("auto", description="truoc | sau | auto (suy từ tên từng file)"),
) -> dict:
    """Extract several images per request; a bad image only fails its own slot."""
    results: List[Optional[dict]] = [None] * len(files)
    images: List[Image.Image] = []
    sides: List[CardSide] = []
    slots: List[int] = []

    for index, file in enumerate(files):
        image, error = decode_upload(file)
        if image is None:
            results[index] = {"filename": file.filename, "error": error}
            continue
        card_side, error = resolve_or_error(side, file.filename)
        if card_side is None:
            results[index] = {"filename": file.filename, "error": error}
            continue
        images.append(image)
        sides.append(card_side)
        slots.append(index)

    t0 = time.perf_counter()
    try:
        raws = run_inference_batch(images, sides)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Lỗi inference theo lô")
        return {"error": str(exc), "n_images": len(images)}
    total_ms = (time.perf_counter() - t0) * 1000

    for slot, card_side, raw in zip(slots, sides, raws):
        results[slot] = build_result(files[slot].filename, card_side, raw)

    n_ok = len(images)
    return {
        "n_images": len(files),
        "model_key": STATE["spec"].key if STATE["spec"] else None,
        "results": results,
        "timing": {
            "total_ms": round(total_ms, 1),
            "ms_per_image": round(total_ms / n_ok, 1) if n_ok else None,
            "images_per_sec": round(n_ok / (total_ms / 1000), 3) if total_ms else None,
            "max_batch_size": MAX_BATCH_SIZE,
            "n_sides": len(set(sides)),
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
