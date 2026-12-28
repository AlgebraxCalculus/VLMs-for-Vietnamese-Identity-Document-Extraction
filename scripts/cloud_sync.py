"""Keep Google Drive, GitHub and Kaggle in step. Runs on Colab, from notebook 07.

    update_code   GitHub → the repo folder on Drive
    push          labelled images and the prepared split → a PRIVATE Kaggle dataset
    pull          adapters and reports of a Kaggle notebook → Drive

Nothing is deleted anywhere. Card images are identity documents: `push` refuses to add a
version to a dataset that is no longer private.
"""

from __future__ import annotations

import datetime as dt
import filecmp
import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from src.data_pipeline.card_split import load_jsonl
from src.data_pipeline.prepare_dataset import sha256_file

logger = logging.getLogger(__name__)

SIDES = ("Front", "Back")
SPLITS = ("train", "val", "test")
SPLIT_FILE = "split/card_split.json"
MARKER = "kaggle_export.json"


class SyncError(RuntimeError):
    """Stopped before anything was written to the destination."""


def find_folder(candidates: Iterable[Path], must_have: Iterable[str]) -> Optional[Path]:
    """First candidate holding every path in `must_have`; the project folder sits in a
    different place depending on whose account mounts Drive."""
    needed = list(must_have)
    return next((c for c in map(Path, candidates) if all((c / n).exists() for n in needed)), None)


# ── GitHub → Drive ─────────────────────────────────────────────────────────

def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, encoding="utf-8").stdout


def update_code(repo: Path, drive_code: Path, backup_root: Path) -> Dict[str, List[str]]:
    """Copy every tracked file to Drive. A Drive file that matches no commit was edited or
    run there, so it is copied to `backup_root` before being replaced."""
    if not (drive_code / "scripts").is_dir():
        raise SyncError(f"{drive_code} không phải thư mục code trên Drive")
    done: Dict[str, List[str]] = {"new": [], "updated": [], "backed_up": []}
    backup = backup_root / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    for name in _git(repo, "ls-files", "-z").split("\0"):
        if not name:
            continue
        source, target = repo / name, drive_code / name
        if target.exists() and filecmp.cmp(source, target, shallow=False):
            continue
        if target.exists():
            blob = _git(repo, "hash-object", "--no-filters", str(target.resolve())).strip()
            known = _git(repo, "log", "--format=", "--raw", "--no-abbrev", "--", name)
            if blob not in known:
                (backup / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(target, backup / name)
                done["backed_up"].append(name)
        done["updated" if target.exists() else "new"].append(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return done


# ── Drive → Kaggle ─────────────────────────────────────────────────────────

def _names(jsonl: Path) -> List[str]:
    return [Path(r["image"].replace("\\", "/")).name for r in load_jsonl(jsonl)]


def _check_prepared(data: Path, side: str) -> None:
    """The prepared split must come from the labels and the manifest that are on Drive now."""
    info = json.loads((data / "dataset_card" / side / "dataset_info.json").read_text(encoding="utf-8"))
    for key, path in (("labels_sha256", data / "draft" / f"{side}_draft.jsonl"),
                      ("split_manifest_sha256", data / SPLIT_FILE)):
        if info.get(key) != sha256_file(str(path)):
            raise SyncError(f"dataset_card/{side} cũ hơn {path.name}: chạy lại mục 4 của notebook 02 "
                            f"rồi đồng bộ lại")


def plan_export(data: Path) -> Dict[str, dict]:
    """{side: {"files": {path in the dataset: source}, "ready": bool, ...}}, nothing copied.

    Only labelled images go in, never whatever else happens to be in the folder.
    """
    plan: Dict[str, dict] = {}
    for side in SIDES:
        draft = data / "draft" / f"{side}_draft.jsonl"
        if not draft.exists():
            raise SyncError(f"Không thấy {draft}")
        files = {f"draft/{draft.name}": draft}
        labelled = set(_names(draft))
        on_disk = {p.name: p for p in (data / side).iterdir() if p.is_file()}
        files.update({f"{side}/{n}": on_disk[n] for n in sorted(labelled & on_disk.keys())})

        prepared, aug = data / "dataset_card" / side, data / "aug_card" / side
        ready = (prepared / "dataset_info.json").exists() and (data / SPLIT_FILE).exists()
        if ready:
            _check_prepared(data, side)
            on_aug = {p.name: p for p in aug.iterdir() if p.is_file()} if aug.is_dir() else {}
            for split in SPLITS:
                files[f"dataset_card/{side}/{split}.jsonl"] = prepared / f"{split}.jsonl"
                for name in _names(prepared / f"{split}.jsonl"):
                    if name in on_disk:
                        files[f"{side}/{name}"] = on_disk[name]
                    elif name in on_aug:
                        files[f"aug_card/{side}/{name}"] = on_aug[name]
                    else:
                        raise SyncError(f"{split}.jsonl mặt {side} trỏ tới ảnh không có trên Drive")
            files[f"dataset_card/{side}/dataset_info.json"] = prepared / "dataset_info.json"
            files[SPLIT_FILE] = data / SPLIT_FILE
        plan[side] = {"files": files, "ready": ready, "labelled": len(labelled),
                      "missing_images": len(labelled - on_disk.keys())}
    return plan


def stage(plan: Dict[str, dict], out: Path) -> dict:
    """Copy the planned files under `out` and describe them in MARKER."""
    info: dict = {"created": dt.datetime.now().isoformat(timespec="seconds"), "sides": {}}
    for side, part in plan.items():
        for name, source in part["files"].items():
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, out / name)
        info["sides"][side] = {
            "ready_to_train": part["ready"], "files": len(part["files"]),
            "labelled": part["labelled"], "missing_images": part["missing_images"],
        }
    (out / MARKER).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def is_private(owner: str, slug: str) -> Optional[bool]:
    """None when the dataset does not exist yet. Any other failure is raised: not knowing
    must never be read as private."""
    import requests
    from kagglehub.clients import build_kaggle_client
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest

    request = ApiGetDatasetRequest()
    request.owner_slug, request.dataset_slug = owner, slug
    try:
        with build_kaggle_client() as client:
            return bool(client.datasets.dataset_api_client.get_dataset(request).is_private)
    except requests.HTTPError as exc:
        # Kaggle answers 403 as well as 404 for a dataset that is not there.
        if exc.response is not None and exc.response.status_code in (403, 404):
            return None
        raise


def push(data: Path, slug: str, notes: str = "") -> str:
    """Upload to `{your account}/{slug}`: created private, or a new version of it."""
    import kagglehub

    owner = kagglehub.whoami()["username"]
    if is_private(owner, slug) is False:
        raise SyncError(f"Dataset {owner}/{slug} đang CÔNG KHAI. Chuyển về Private trên Kaggle "
                        f"(Settings → Sharing) rồi chạy lại.")
    plan = plan_export(data)
    with tempfile.TemporaryDirectory() as tmp:
        info = stage(plan, Path(tmp))
        for side, row in info["sides"].items():
            logger.info("%s: %d file, %d nhãn, thiếu ảnh %d, train được: %s", side, row["files"],
                        row["labelled"], row["missing_images"], "có" if row["ready_to_train"] else "CHƯA")
        kagglehub.dataset_upload(f"{owner}/{slug}", tmp, version_notes=notes or info["created"])
    if is_private(owner, slug) is False:
        raise SyncError(f"{owner}/{slug} vừa tải lên nhưng KHÔNG ở chế độ riêng tư, đổi lại ngay")
    return f"{owner}/{slug}"


# ── Kaggle → Drive ─────────────────────────────────────────────────────────

def merge_outputs(output: Path, data: Path) -> Dict[str, List[str]]:
    """Copy runs and reports to Drive without replacing anything finished there."""
    done: Dict[str, List[str]] = {"copied": [], "kept": []}
    for config in sorted(output.rglob("checkpoints_card/seed*/*/run_config.json")):
        run = config.parent
        name = f"checkpoints_card/{run.parent.name}/{run.name}"
        target = data / name
        existing = target / "run_config.json"
        clash = existing.exists() and json.loads(existing.read_text(encoding="utf-8")) != \
            json.loads(config.read_text(encoding="utf-8"))
        if (target / "vlm_meta.json").exists() or clash:
            done["kept"].append(name)
            continue
        shutil.copytree(run, target, dirs_exist_ok=True)
        done["copied"].append(name)
    for report in sorted(output.rglob("result_card/seed*/*/eval_*.json*")):
        name = f"result_card/{report.parent.parent.name}/{report.parent.name}/{report.name}"
        target = data / name
        if target.exists():
            if not filecmp.cmp(report, target, shallow=False):
                done["kept"].append(name)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(report, target)
        done["copied"].append(name)
    return done


def pull(notebook: str, data: Path) -> Dict[str, List[str]]:
    """`notebook` is owner/slug, as in kaggle.com/code/owner/slug."""
    import kagglehub

    return merge_outputs(Path(kagglehub.notebook_output_download(notebook, force_download=True)), data)
