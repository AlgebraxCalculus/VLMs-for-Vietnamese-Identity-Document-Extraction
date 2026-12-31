"""Load a VLM in 4-bit NF4 with gradient checkpointing and attach a LoRA adapter."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch

from src.models.vlm_registry import (
    SHARED_LORA_ALPHA,
    SHARED_LORA_DROPOUT,
    SHARED_LORA_R,
    SHARED_LORA_TARGETS,
    VLMSpec,
    assert_no_vision_lora,
    build_lora_target_regex,
    resolve,
)
from src.models.vlm_registry import load_processor as _registry_load_processor

logger = logging.getLogger(__name__)


@dataclass
class LoraSettings:
    model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    # Kept identical across the comparison set — this is a control variable.
    lora_r: int = SHARED_LORA_R
    lora_alpha: int = SHARED_LORA_ALPHA
    lora_dropout: float = SHARED_LORA_DROPOUT
    target_modules: List[str] = field(default_factory=lambda: list(SHARED_LORA_TARGETS))
    freeze_vision: bool = True
    compute_dtype: str = "bfloat16"
    # None means: resolve from `model_name` via the registry.
    spec: Optional[VLMSpec] = None

    def resolved_spec(self) -> VLMSpec:
        return self.spec if self.spec is not None else resolve(self.model_name)


def _resolve_dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def build_bnb_config(compute_dtype: torch.dtype):
    """QLoRA quantization config, reused by evaluate.py and app/main.py."""
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def load_processor(model_name: str, spec: Optional[VLMSpec] = None):
    spec = spec if spec is not None else resolve(model_name)
    return _registry_load_processor(model_name, spec)


def load_model_4bit(settings: LoraSettings, use_gradient_checkpointing: bool = True):
    """Load the base model in 4-bit, prepare it for k-bit training, attach LoRA."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText

    spec = settings.resolved_spec()
    compute_dtype = _resolve_dtype(settings.compute_dtype)
    logger.info(
        "Tải %s [%s] ở 4-bit NF4 (compute=%s)...",
        settings.model_name, spec.key, settings.compute_dtype,
    )
    if spec.gated:
        logger.info("Model gated — cần đã accept license + `huggingface-cli login`")

    model = AutoModelForImageTextToText.from_pretrained(
        settings.model_name,
        quantization_config=build_bnb_config(compute_dtype),
        device_map="auto",
        torch_dtype=compute_dtype,
        trust_remote_code=True,
    )
    keep_float32(model, float32_layers(spec, settings.compute_dtype))

    # Pass use_reentrant here and never call gradient_checkpointing_enable() again:
    # a double enable with the default reentrant=True blocks gradient flow.
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=use_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if use_gradient_checkpointing:
        model.config.use_cache = False

    # Vision module names differ per family, so they come from the registry.
    if settings.freeze_vision:
        frozen = 0
        for name, param in model.named_parameters():
            if any(prefix in name for prefix in spec.vision_prefixes):
                param.requires_grad = False
                frozen += 1
        logger.info(
            "Đã đóng băng %d tham số vision tower (prefix=%s)", frozen, spec.vision_prefixes
        )
        if frozen == 0:
            logger.warning(
                "Không match được tham số vision nào với prefix=%s. Kiểm tra lại tên "
                "module: print([n for n, _ in model.named_modules()][:80])",
                spec.vision_prefixes,
            )

    target_regex = build_lora_target_regex(settings.target_modules, spec.vision_prefixes)
    logger.info("LoRA target_modules (regex): %s", target_regex)

    lora_config = LoraConfig(
        r=settings.lora_r,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        target_modules=target_regex,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    trainable, total = _log_trainable(model)
    if trainable == 0:
        raise RuntimeError(
            f"LoRA không gắn được module nào với regex {target_regex}. "
            f"Kiểm tra tên module thật của {settings.model_name}."
        )
    assert_no_vision_lora(model, spec)
    if settings.freeze_vision:
        skip_vision_graph(model, spec)

    processor = load_processor(settings.model_name, spec)
    _check_padding_side(processor)
    return model, processor


def float32_layers(spec: VLMSpec, compute_dtype: str) -> List[str]:
    """Layers to compute in float32 for this run; only float16 is short of range."""
    return list(spec.float32_layers) if compute_dtype == "float16" else []


def keep_float32(model, layers: List[str]) -> None:
    """Compute `layers` in float32, also under autocast."""
    def as_float32(module):
        forward = module.forward

        def run(x):
            with torch.autocast(x.device.type, enabled=False):
                return forward(x.float())
        return run

    modules = dict(model.named_modules())
    for layer in layers:
        names = [n for n in modules if n == layer or n.endswith("." + layer)]
        if len(names) != 1:
            raise RuntimeError(f"Cần đúng 1 lớp {layer} để giữ ở float32, tìm thấy {len(names)}")
        module = modules[names[0]]
        module.compute_dtype, module.compute_type_is_set = torch.float32, True
        module.forward = as_float32(module)
        logger.info("Lớp %s tính ở float32", names[0])


def skip_vision_graph(model, spec: VLMSpec) -> None:
    """Run the frozen vision tower without autograd; k-bit preparation otherwise makes it
    keep activations that nothing uses (about 10 GB for Llama, too much for an L4)."""
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] in spec.vision_prefixes:
            module.forward = torch.no_grad()(module.forward)
            logger.info("Vision tower %s chạy không lưu đồ thị gradient", name)


def _check_padding_side(processor) -> None:
    """The train collator masks `labels[i, :prompt_len]`, which assumes right padding."""
    side = getattr(processor.tokenizer, "padding_side", None)
    if side is not None and side != "right":
        logger.warning(
            "padding_side='%s' — collator cần 'right'. Đang ép về 'right'.", side
        )
        processor.tokenizer.padding_side = "right"


def _log_trainable(model) -> Tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100 * trainable / total if total else 0.0
    logger.info("Trainable params: %s / %s (%.4f%%)", f"{trainable:,}", f"{total:,}", pct)
    if pct > 2.0:
        logger.warning(
            "Trainable %.2f%% cao bất thường (>2%%) — LoRA có thể đã gắn vào vision tower.",
            pct,
        )
    return trainable, total


def trainable_params_pct(model) -> float:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return 100 * trainable / total if total else 0.0


if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="Qwen/Qwen2.5-VL-3B-Instruct")
    a = ap.parse_args()
    m, p = load_model_4bit(LoraSettings(model_name=a.model_name))
    print("OK — model & processor sẵn sàng train.")
