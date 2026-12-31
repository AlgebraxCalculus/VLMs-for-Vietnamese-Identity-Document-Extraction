"""Per-family VLM configuration: shared control variables here, architecture
differences in `VLMSpec`."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger(__name__)


# Identical for every model so the LoRA budget is comparable.
SHARED_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)

# Applied in train/eval/serve alike: a mismatch shifts the image-token count and
# breaks prompt masking.
SHARED_IMAGE_MAX_SIDE: int = 1024

SHARED_LORA_R: int = 16
SHARED_LORA_ALPHA: int = 32
SHARED_LORA_DROPOUT: float = 0.05


@dataclass(frozen=True)
class VLMSpec:
    key: str
    model_id: str
    family: str
    # Reported only; 4-bit weights are repacked so `numel()` is misleading.
    params_b: float = 0.0
    # bf16 snapshot size on disk, used to choose the download location.
    weights_gb: float = 0.0
    processor_kwargs: Dict[str, Any] = field(default_factory=dict)
    # Vision tower module prefixes: used to freeze them and to block LoRA.
    vision_prefixes: Tuple[str, ...] = ()
    # Layers whose output overflows float16; computed in float32 when the rest is float16.
    float32_layers: Tuple[str, ...] = ()
    max_length: int = 1536
    # True for architectures that expand image tokens into the text sequence.
    image_tokens_in_text: bool = True
    # Processor wants images as [[img], [img], ...] instead of a flat list.
    nested_images: bool = False
    min_transformers: str = "4.45.0"
    gated: bool = False
    notes: str = ""

    @property
    def lora_target_regex(self) -> str:
        return build_lora_target_regex(SHARED_LORA_TARGETS, self.vision_prefixes)


def build_lora_target_regex(
    targets: Sequence[str], vision_prefixes: Sequence[str]
) -> str:
    """Build a PEFT `target_modules` regex that excludes the vision tower."""
    # InternViT and Llama's ViT also name their linears q_proj/k_proj/v_proj, so a
    # plain name list would attach adapters to the frozen 4-bit vision layers.
    suffix = "|".join(re.escape(t) for t in targets)
    if not vision_prefixes:
        return rf".*\.(?:{suffix})$"
    blocked = "|".join(re.escape(p) for p in vision_prefixes)
    return rf"^(?!.*\b(?:{blocked})\b).*\.(?:{suffix})$"


REGISTRY: Dict[str, VLMSpec] = {
    "qwen": VLMSpec(
        key="qwen",
        model_id="Qwen/Qwen2.5-VL-3B-Instruct",
        family="qwen2_5_vl",
        params_b=3.7,
        weights_gb=7.5,
        # max_pixels=1280*28*28 caps the image at 1280 tokens.
        processor_kwargs={"min_pixels": 256 * 28 * 28, "max_pixels": 1280 * 28 * 28},
        vision_prefixes=("visual",),
        # Reaches about 74,000 on the card images; float16 stops at 65,504 and gives nan.
        float32_layers=("visual.blocks.31.mlp.down_proj",),
        # Headroom depends on aspect ratio; a squarer image overflows 1536 and
        # truncates the JSON answer, which shows up as loss = 0.0.
        max_length=2048,
        image_tokens_in_text=True,
        min_transformers="4.49.0",
        notes="Anchor — model đang fine-tune. Native dynamic resolution ViT + M-RoPE, early fusion.",
    ),
    "qwen7b": VLMSpec(
        key="qwen7b",
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        family="qwen2_5_vl",
        params_b=8.3,
        weights_gb=16.6,
        processor_kwargs={"min_pixels": 256 * 28 * 28, "max_pixels": 1280 * 28 * 28},
        vision_prefixes=("visual",),
        max_length=2048,
        image_tokens_in_text=True,
        min_transformers="4.49.0",
        notes=(
            "Điểm tham chiếu cùng họ với `qwen`, chỉ khác kích thước. Chính model này tạo "
            "nhãn nháp, nên điểm của nó có thể được lợi: phải nêu rõ khi báo cáo."
        ),
    ),
    "internvl": VLMSpec(
        key="internvl",
        model_id="OpenGVLab/InternVL3_5-2B-HF",
        family="internvl",
        params_b=2.3,
        weights_gb=4.5,
        # max_patches=6 keeps the image budget near Qwen's; the default 12 overflows.
        processor_kwargs={"crop_to_patches": True, "min_patches": 1, "max_patches": 6},
        vision_prefixes=("vision_tower",),
        max_length=3072,
        image_tokens_in_text=True,
        min_transformers="4.52.1",
        notes="InternViT-300M + Qwen3-2B, dynamic tiling 448px, early fusion.",
    ),
    "llama_vision": VLMSpec(
        key="llama_vision",
        model_id="meta-llama/Llama-3.2-11B-Vision-Instruct",
        family="mllama",
        params_b=10.6,
        # ~21GB, does not fit a free Google Drive.
        weights_gb=21.5,
        processor_kwargs={},
        vision_prefixes=("vision_model",),
        # Image tokens enter via cross-attention, so the text sequence stays short.
        max_length=2048,
        image_tokens_in_text=False,
        nested_images=True,
        min_transformers="4.45.0",
        gated=True,
        notes=(
            "ViT-H tile 560px + cross-attention adapter. LoRA sẽ gắn cả lên "
            "`cross_attn` của language model — đó là giao diện vision→text của kiến "
            "trúc này, tương ứng với việc Qwen self-attend lên token ảnh. Hệ quả: "
            "số tham số trainable nhiều hơn 2 model kia → phải báo cáo cột "
            "trainable_params_pct để minh bạch."
        ),
    ),
}

_MATCH_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("internvl", (r"internvl",)),
    ("llama_vision", (r"llama.*vision", r"mllama")),
    ("qwen7b", (r"qwen2\.5-vl-7b", r"qwen7b")),
    ("qwen", (r"qwen.*vl",)),
)


def resolve(name: str) -> VLMSpec:
    """Look up a `VLMSpec` by key, model_id, or a checkpoint path containing the name."""
    if name in REGISTRY:
        return REGISTRY[name]

    lowered = name.lower().replace("\\", "/")
    for spec in REGISTRY.values():
        if spec.model_id.lower() == lowered:
            return spec
    for key, patterns in _MATCH_RULES:
        if any(re.search(p, lowered) for p in patterns):
            return REGISTRY[key]

    raise KeyError(
        f"Không suy được họ VLM từ '{name}'. Truyền --model_key một trong: "
        f"{sorted(REGISTRY)}, hoặc thêm entry mới vào REGISTRY."
    )


def check_available(spec: VLMSpec) -> Tuple[bool, str]:
    """Return `(True, "ok")` or `(False, reason)` without loading any weights."""
    try:
        import transformers
    except ImportError:
        return False, "chưa cài transformers"

    current = transformers.__version__
    try:
        from packaging.version import Version

        if Version(current) < Version(spec.min_transformers):
            return False, f"cần transformers>={spec.min_transformers}, đang có {current}"
    except ImportError:  # pragma: no cover - packaging ships with transformers
        logger.warning("Không có `packaging` → bỏ qua kiểm tra version transformers")

    if spec.gated:
        logger.info(
            "%s là model gated: cần accept license trên HF + `huggingface-cli login`",
            spec.model_id,
        )
    return True, "ok"


# Non-inference files: Meta's original .pth, GGUF quantizations, TF/Flax checkpoints.
SNAPSHOT_IGNORE: Tuple[str, ...] = ("*.pth", "original/*", "*.gguf", "*.msgpack", "*.h5")

# Colab SSD: large but wiped when the session ends.
COLAB_SSD_MODELS: str = "/content/models"

_DISK_HEADROOM: float = 1.15


def snapshot_complete(model_dir: Union[str, "Path"]) -> Tuple[bool, str]:
    """Check a downloaded model directory holds every shard, reading metadata only."""
    directory = Path(model_dir)
    # `config.json` alone is not enough: it downloads before the heavy shards.
    if not (directory / "config.json").is_file():
        return False, "chưa có config.json"

    index_path = directory / "model.safetensors.index.json"
    if not index_path.is_file():
        # Single-shard model: no index file.
        for single in ("model.safetensors", "pytorch_model.bin"):
            if (directory / single).is_file():
                return True, "ok"
        return False, "không có file trọng số nào"

    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shards = sorted(set(index["weight_map"].values()))
    except (ValueError, KeyError, OSError) as exc:
        return False, f"index shard hỏng ({exc})"

    missing = [s for s in shards if not (directory / s).is_file()]
    if missing:
        return False, f"thiếu {len(missing)}/{len(shards)} shard (vd {missing[0]})"

    # Safetensors headers sit outside `total_size`, so a smaller total means a
    # half-written shard.
    total_size = index.get("metadata", {}).get("total_size")
    if total_size:
        on_disk = sum((directory / s).stat().st_size for s in shards)
        if on_disk < total_size:
            return False, (
                f"shard ghi dở: {on_disk / 2**30:.1f}GB trên đĩa < "
                f"{total_size / 2**30:.1f}GB theo index"
            )
    return True, "ok"


def free_gb(path: Union[str, "Path"]) -> Optional[float]:
    """Free space (GB) of the volume holding `path`, walking up to an existing parent."""
    directory = Path(path).resolve()
    for candidate in (directory, *directory.parents):
        if candidate.exists():
            try:
                return shutil.disk_usage(str(candidate)).free / 2**30
            except OSError:
                return None
    return None


def resolve_model_dir(
    spec_or_id: Union[VLMSpec, str],
    drive_models_dir: Union[str, "Path"],
    ssd_models_dir: Union[str, "Path"] = COLAB_SSD_MODELS,
    weights_gb: Optional[float] = None,
) -> Path:
    """Pick where the base snapshot lives: an existing copy, then Drive, then Colab SSD."""
    if isinstance(spec_or_id, VLMSpec):
        model_id = spec_or_id.model_id
        size_gb = spec_or_id.weights_gb if weights_gb is None else weights_gb
    else:
        model_id = spec_or_id
        size_gb = weights_gb or 0.0

    name = model_id.split("/")[-1]
    on_drive = Path(drive_models_dir) / name
    on_ssd = Path(ssd_models_dir) / name

    for candidate in (on_drive, on_ssd):
        ok, _ = snapshot_complete(candidate)
        if ok:
            logger.info("Dùng snapshot đã có: %s", candidate)
            return candidate

    if not size_gb:
        return on_drive

    free = free_gb(on_drive)
    needed = size_gb * _DISK_HEADROOM
    if free is None or free >= needed:
        return on_drive

    logger.warning(
        "Drive chỉ còn %.1fGB, cần ~%.1fGB cho %s → tải xuống SSD Colab %s "
        "(mất khi ngắt phiên, phải tải lại ở notebook sau; checkpoint vẫn nằm trên Drive)",
        free, needed, name, on_ssd,
    )
    return on_ssd


def ensure_snapshot(
    spec_or_id: Union[VLMSpec, str],
    model_dir: Union[str, "Path"],
    hf_token: Optional[str] = None,
) -> Path:
    """Download whatever `model_dir` is missing (resumable) and re-check completeness."""
    from huggingface_hub import snapshot_download

    model_id = spec_or_id.model_id if isinstance(spec_or_id, VLMSpec) else spec_or_id
    directory = Path(model_dir)

    ok, reason = snapshot_complete(directory)
    if ok:
        logger.info("Snapshot đã đủ file: %s", directory)
        return directory

    free = free_gb(directory)
    logger.info(
        "Tải %s → %s (%s%s)", model_id, directory, reason,
        f"; đĩa còn {free:.1f}GB" if free is not None else "",
    )
    directory.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=model_id,
        local_dir=str(directory),
        ignore_patterns=list(SNAPSHOT_IGNORE),
        token=hf_token,
    )

    ok, reason = snapshot_complete(directory)
    if not ok:
        free = free_gb(directory)
        disk = f" Đĩa còn {free:.1f}GB." if free is not None else ""
        raise RuntimeError(
            f"Tải xong nhưng snapshot vẫn thiếu file tại {directory}: {reason}.{disk} "
            f"Thường là hết dung lượng đĩa — xoá bớt trên Drive, hoặc đặt "
            f"ssd_models_dir='{COLAB_SSD_MODELS}' để tải xuống SSD Colab."
        )
    logger.info("✓ Snapshot đủ file: %s", directory)
    return directory


def preprocess_image(image, spec: Optional[VLMSpec] = None):
    """Shrink in-place to `SHARED_IMAGE_MAX_SIDE`; the single resize used by train/eval/serve."""
    from PIL import Image as _Image

    image.thumbnail((SHARED_IMAGE_MAX_SIDE, SHARED_IMAGE_MAX_SIDE), _Image.Resampling.LANCZOS)
    return image


def images_arg(images: List[Any], spec: VLMSpec) -> List[Any]:
    if spec.nested_images:
        return [[img] for img in images]
    return images


def build_gen_kwargs(max_new_tokens: int = 512) -> Dict[str, Any]:
    """Greedy decoding for every model and mode; per-model defaults would not be comparable."""
    return {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "repetition_penalty": 1.0,
    }


def load_processor(source: str, spec: VLMSpec):
    """Load the AutoProcessor and apply `spec.processor_kwargs`."""
    from transformers import AutoProcessor

    kwargs = dict(spec.processor_kwargs)
    try:
        processor = AutoProcessor.from_pretrained(source, trust_remote_code=True, **kwargs)
        if kwargs:
            logger.info("Processor %s: áp kwargs qua from_pretrained %s", spec.key, kwargs)
        return processor
    except (TypeError, ValueError) as exc:
        logger.warning(
            "from_pretrained không nhận %s (%s) → tải trơn rồi gán thuộc tính",
            list(kwargs), exc,
        )

    processor = AutoProcessor.from_pretrained(source, trust_remote_code=True)
    image_processor = getattr(processor, "image_processor", None)
    for name, value in kwargs.items():
        target = image_processor if hasattr(image_processor, name) else None
        if target is None:
            logger.warning(
                "Processor %s không có thuộc tính '%s' → BỎ QUA. Ngân sách token ảnh "
                "có thể lệch so với các model khác, chạy `python -m "
                "src.models.vlm_registry --model %s --image <ảnh>` để kiểm tra.",
                spec.key, name, spec.key,
            )
            continue
        setattr(target, name, value)
        logger.info("Processor %s: đặt image_processor.%s = %r", spec.key, name, value)
    return processor


def assert_no_vision_lora(model, spec: VLMSpec) -> None:
    """Fail if any vision-tower parameter is trainable."""
    if not spec.vision_prefixes:
        return
    leaked = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and any(p in name for p in spec.vision_prefixes)
    ]
    if leaked:
        raise RuntimeError(
            f"LoRA/gradient đã lọt vào vision tower của {spec.key} "
            f"({len(leaked)} param, vd: {leaked[:3]}). "
            f"Kiểm tra vision_prefixes={spec.vision_prefixes} và lora_target_regex."
        )
    logger.info("✓ Vision tower %s đã đóng băng hoàn toàn", spec.vision_prefixes)


def probe_image_tokens(processor, spec: VLMSpec, image, prompt_text: str) -> Dict[str, int]:
    """Measure the image tokens one image expands to, without loading the model."""
    batch = processor(
        text=[prompt_text],
        images=images_arg([image], spec),
        return_tensors="pt",
    )
    seq_len = int(batch["input_ids"].shape[1])
    text_only_len = len(processor.tokenizer(prompt_text)["input_ids"])
    return {
        "seq_len": seq_len,
        "text_only_len": text_only_len,
        "image_tokens": seq_len - text_only_len,
        "max_length": spec.max_length,
        "headroom": spec.max_length - seq_len,
    }


def count_image_tokens(inputs, config) -> int:
    """Visual tokens the language model sees for one image, counted on the real input."""
    tiles = inputs.get("aspect_ratio_mask")
    if tiles is not None:
        # Mllama keeps them out of the text: every used tile gives its patches plus one
        # class token to the cross-attention layers.
        vision = config.vision_config
        return int(tiles.sum()) * ((vision.image_size // vision.patch_size) ** 2 + 1)
    token = getattr(config, "image_token_id", None)
    if token is None:
        token = config.image_token_index
    return int((inputs["input_ids"] == token).sum())


def _main() -> None:
    """Smoke test: load the processor only and print the image-token budget."""
    from PIL import Image

    from src.utils.cccd_schema import (
        SYSTEM_PROMPT,
        CardSide,
        build_user_prompt,
        infer_side_from_filename,
    )

    parser = argparse.ArgumentParser(description="Probe ngân sách token ảnh của một VLM")
    parser.add_argument("--model", default="qwen", help=f"key hoặc model_id; key: {sorted(REGISTRY)}")
    parser.add_argument("--image", help="Đường dẫn 1 ảnh CCCD thật (bắt buộc khi probe token)")
    parser.add_argument(
        "--check_dir",
        help="Chỉ kiểm tra thư mục snapshot đã tải đủ trọng số chưa rồi thoát "
             "(không cần transformers, không cần ảnh)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    spec = resolve(args.model)

    if args.check_dir:
        ok, reason = snapshot_complete(args.check_dir)
        free = free_gb(args.check_dir)
        print(f"\n=== snapshot {args.check_dir} ===")
        print(f"đủ file       : {ok} ({reason})")
        print(f"cần khoảng    : {spec.weights_gb:.1f} GB cho {spec.model_id}")
        if free is not None:
            print(f"đĩa còn trống : {free:.1f} GB")
        if not ok:
            print("\n→ Chạy lại cell tải model (snapshot_download resume được), "
                  "hoặc dùng ensure_snapshot(spec, dir).")
        print()
        return

    if not args.image:
        parser.error("cần --image để probe token ảnh (hoặc --check_dir để kiểm tra snapshot)")
    ok, reason = check_available(spec)
    print(f"\n=== {spec.key} — {spec.model_id} ===")
    print(f"available     : {ok} ({reason})")
    print(f"family        : {spec.family}")
    print(f"vision_prefix : {spec.vision_prefixes}")
    print(f"lora_regex    : {spec.lora_target_regex}")
    if not ok:
        return

    processor = load_processor(spec.model_id, spec)
    if getattr(processor.tokenizer, "padding_side", "right") != "right":
        print(f"⚠ padding_side = {processor.tokenizer.padding_side} (train.py cần 'right')")

    image = Image.open(args.image).convert("RGB")
    original = image.size
    preprocess_image(image, spec)

    side = infer_side_from_filename(args.image)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": build_user_prompt(side)},
            ],
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    stats = probe_image_tokens(processor, spec, image, text)
    print(f"\nảnh           : {original} → {image.size} (side={side.value})")
    print(f"seq_len       : {stats['seq_len']}")
    print(f"text_only_len : {stats['text_only_len']}")
    print(f"image_tokens  : {stats['image_tokens']}"
          f"{'  (kiến trúc này không nở token ảnh vào text)' if not spec.image_tokens_in_text else ''}")
    print(f"max_length    : {stats['max_length']}  → headroom {stats['headroom']}")
    if stats["headroom"] < 256:
        print("⚠ headroom < 256 token: phần JSON đáp án có nguy cơ bị truncate. "
              "Hạ max_patches / nâng max_length.")
    print()


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    _main()
