"""Where and with what a report was produced: GPU, library versions, model revision."""

from __future__ import annotations

import platform
from importlib import metadata
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

_LIBRARIES = ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "paddlepaddle",
              "paddlepaddle-gpu", "paddleocr", "vietocr")


def gpu_info() -> Dict[str, object]:
    """GPU name and VRAM, so a report says which machine produced it."""
    try:
        import torch
    except ImportError:
        return {"gpu": "n/a (chưa cài torch)"}
    if not torch.cuda.is_available():
        return {"gpu": "cpu", "torch": torch.__version__}
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu": props.name,
        "vram_gb": round(props.total_memory / 2**30, 1),
        "torch": torch.__version__,
    }


def environment() -> Dict[str, object]:
    versions = {}
    for name in _LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return {**gpu_info(), "python": platform.python_version(), "libraries": versions}


def snapshot_revision(model_dir: Union[str, Path, None]) -> Optional[str]:
    """Commit of a snapshot downloaded with `local_dir`, or None when it was not recorded.

    huggingface_hub writes the commit on the first line of a small file per weight file."""
    if not model_dir:
        return None
    records = Path(model_dir) / ".cache" / "huggingface" / "download"
    commits = set()
    for path in records.glob("*.metadata"):
        lines = path.read_text(encoding="utf-8").splitlines()
        if lines and len(lines[0].strip()) == 40:
            commits.add(lines[0].strip())
    return commits.pop() if len(commits) == 1 else None


def timing(values_ms: Sequence[float]) -> Dict[str, float]:
    """Median, p95 (nearest rank) and mean of a list of milliseconds."""
    ordered = sorted(values_ms)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {
        "p50": round(median, 1),
        "p95": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 1),
        "mean": round(sum(ordered) / len(ordered), 1),
    }
