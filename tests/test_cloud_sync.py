"""Drive, GitHub and Kaggle sync, and the Kaggle runner. All identities here are made up."""

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import cloud_sync as sync  # noqa: E402
import kaggle_train as kt  # noqa: E402


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, list):
        content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in content)
    elif isinstance(content, dict):
        content = json.dumps(content)
    path.write_text(content, encoding="utf-8", newline="\n")


def record(name):
    return {"image": name, "conversations": [{"value": "<image>"}, {"value": '{"ho_va_ten": "Tên Bịa"}'}]}


class TempCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "Data"

    def make_data(self, prepared=("Front", "Back")):
        write(self.data / sync.SPLIT_FILE, {"images": {}})
        for side in sync.SIDES:
            names = [f"cccd_{side.lower()}_{i}.png" for i in range(4)]
            for n in names + ["CHAN_DUNG.jpg"]:
                write(self.data / side / n, n)
            write(self.data / f"draft/{side}_draft.jsonl", [record(n) for n in names])
            if side not in prepared:
                continue
            aug = f"/content/drive/MyDrive/Data/aug_card/{side}/cccd_{side.lower()}_0_aug0.png"
            write(self.data / "aug_card" / side / Path(aug).name, "aug")
            folder = self.data / "dataset_card" / side
            write(folder / "train.jsonl", [record(names[0]), record(aug), record(names[1])])
            write(folder / "val.jsonl", [record(names[2])])
            write(folder / "test.jsonl", [record(names[3])])
            write(folder / "dataset_info.json", {
                "labels_sha256": sync.sha256_file(self.data / f"draft/{side}_draft.jsonl"),
                "split_manifest_sha256": sync.sha256_file(self.data / sync.SPLIT_FILE)})


class Export(TempCase):
    def test_only_labelled_images_are_exported(self):
        self.make_data()
        info = sync.stage(sync.plan_export(self.data), self.root / "out")
        names = {p.name for p in (self.root / "out").rglob("*") if p.is_file()}
        self.assertNotIn("CHAN_DUNG.jpg", names)
        self.assertIn("cccd_front_0_aug0.png", names)
        self.assertIn("card_split.json", names)
        self.assertTrue(info["sides"]["Back"]["ready_to_train"])

    def test_unprepared_side_is_marked(self):
        self.make_data(prepared=("Front",))
        plan = sync.plan_export(self.data)
        self.assertEqual((plan["Front"]["ready"], plan["Back"]["ready"]), (True, False))

    def test_labels_changed_after_the_split_was_prepared(self):
        self.make_data()
        write(self.data / "draft/Front_draft.jsonl", [record("cccd_front_0.png")])
        with self.assertRaisesRegex(sync.SyncError, "notebook 02"):
            sync.plan_export(self.data)

    def test_public_dataset_is_refused_before_upload(self):
        self.make_data()
        hub = mock.MagicMock()
        hub.whoami.return_value = {"username": "someone"}
        with mock.patch.dict(sys.modules, {"kagglehub": hub}):
            with mock.patch.object(sync, "is_private", return_value=False):
                with self.assertRaisesRegex(sync.SyncError, "CÔNG KHAI"):
                    sync.push(self.data, "cards")
            hub.dataset_upload.assert_not_called()
            with mock.patch.object(sync, "is_private", side_effect=[None, True]):
                self.assertEqual(sync.push(self.data, "cards"), "someone/cards")
            hub.dataset_upload.assert_called_once()


class UpdateCode(TempCase):
    def git(self, *args):
        subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
                        "-c", "core.autocrlf=false", *args], check=True, capture_output=True)

    def test_edited_file_is_backed_up_and_old_version_is_not(self):
        self.repo, drive = self.root / "repo", self.root / "drive"
        self.repo.mkdir()
        self.git("init", "-q")
        write(self.repo / "scripts/a.py", "v1\n")
        write(self.repo / "b.ipynb", "v1\n")
        self.git("add", "."), self.git("commit", "-qm", "1")
        write(drive / "scripts/a.py", "v1\n")
        write(drive / "b.ipynb", "run on Colab\n")
        write(drive / "only_on_drive.ipynb", "x")
        write(self.repo / "scripts/a.py", "v2\n")
        write(self.repo / "src/c.py", "new\n")
        write(self.repo / "b.ipynb", "v2\n")
        self.git("add", "."), self.git("commit", "-qm", "2")

        done = sync.update_code(self.repo, drive, self.root / "bak")
        self.assertEqual(done, {"new": ["src/c.py"], "updated": ["b.ipynb", "scripts/a.py"], "backed_up": ["b.ipynb"]})
        self.assertEqual((drive / "b.ipynb").read_text(), "v2\n")
        self.assertEqual([p.read_text() for p in (self.root / "bak").rglob("*.ipynb")], ["run on Colab\n"])
        self.assertTrue((drive / "only_on_drive.ipynb").exists())
        self.assertEqual(sync.update_code(self.repo, drive, self.root / "bak"),
                         {"new": [], "updated": [], "backed_up": []})


class MergeOutputs(TempCase):
    RUN = "checkpoints_card/seed42/qwen-cccd-lora-front"

    def test_finished_runs_and_reports_on_drive_are_kept(self):
        out = self.root / "output/Data"
        write(out / self.RUN / "run_config.json", {"seed": 42})
        write(out / self.RUN / "vlm_meta.json", {"new": 1})
        write(out / "result_card/seed42/front/eval_qwen_ft_front.json", {"fa": 1})
        first = sync.merge_outputs(out.parent, self.data)
        self.assertEqual((len(first["copied"]), first["kept"]), (2, []))
        write(out / self.RUN / "vlm_meta.json", {"new": 2})
        write(out / "result_card/seed42/front/eval_qwen_ft_front.json", {"fa": 2})
        self.assertEqual(sync.merge_outputs(out.parent, self.data)["copied"], [])
        self.assertEqual(json.loads((self.data / self.RUN / "vlm_meta.json").read_text()), {"new": 1})

    def test_unfinished_run_with_other_settings_is_kept(self):
        write(self.root / "output" / self.RUN / "run_config.json", {"epochs": 3})
        write(self.data / self.RUN / "run_config.json", {"epochs": 2})
        self.assertEqual(sync.merge_outputs(self.root / "output", self.data)["kept"], [self.RUN])


class KaggleRunner(TempCase):
    def setUp(self):
        super().setUp()
        self.make_data()
        self.input = self.root / "input"
        sync.stage(sync.plan_export(self.data), self.input / "datasets/someone/cards")
        self.out = self.root / "working/Data"

    def main(self, *extra):
        return kt.main(["--model_key", "qwen", "--side", "Front", "--seed", "42", "--epochs", "3",
                        "--deadline", str(time.time() + 60), "--model_dir", "/m", "--input_root", str(self.input),
                        "--out", str(self.out), "--work", str(self.root / "w"), *extra])

    def test_splits_name_images_only_and_every_image_resolves(self):
        images = kt.localize(kt.find_dataset(self.input, "Front"), "Front", self.root / "w")
        names = [r["image"] for r in kt.load_jsonl(self.root / "w/train.jsonl")]
        self.assertEqual(names, ["cccd_front_0.png", "cccd_front_0_aug0.png", "cccd_front_1.png"])
        self.assertTrue(all((images / n).exists() for n in names))

    def test_full_run_then_rerun_does_not_score_twice(self):
        def fake(cmd, deadline):
            calls.append(cmd)
            if "evaluate.py" in cmd[0]:
                report = Path(cmd[cmd.index("--report_path") + 1])
                write(report, {})
                write(report.with_name(f"{report.stem}_preds.jsonl"), [])
            else:
                write(Path(cmd[cmd.index("--output_dir") + 1]) / "checkpoint-5/x", "")
            return True

        calls = []
        with mock.patch.object(kt, "run_until", side_effect=fake):
            self.main("--zero_shot")
            self.assertEqual([c[0] for c in calls], ["scripts/train.py"] + ["scripts/evaluate.py"] * 2)
            self.assertIn("--adapter_dir", calls[1])
            self.assertIn("--zero_shot", calls[2])
            self.assertEqual(list(self.out.rglob("checkpoint-*")), [])
            calls.clear()
            self.main("--zero_shot")
            self.assertEqual([c[0] for c in calls], ["scripts/train.py"])

    def test_deadline_stops_cleanly_and_next_session_restores_the_furthest_copy(self):
        name = "checkpoints_card/seed42/qwen-cccd-lora-front"
        for version, step in (("v1", 100), ("v2", 300), ("v3", 200)):
            write(self.input / version / "Data" / name / f"checkpoint-{step}/x", "")
        with mock.patch.object(kt, "run_until", return_value=False) as run:
            self.assertEqual(self.main(), 0)
        run.assert_called_once()
        self.assertEqual(kt.last_step(self.out / name), 300)

    def test_reports_of_earlier_sessions_are_brought_back_for_this_model_only(self):
        folder = self.input / "v1/Data/result_card/seed42/front"
        for model in ("qwen", "internvl"):
            write(folder / f"eval_{model}_ft_front.json", {})
        with mock.patch.object(kt, "run_until", return_value=False):
            self.main()
        self.assertEqual([p.name for p in self.out.rglob("eval_*")], ["eval_qwen_ft_front.json"])

    def test_time_limit_is_enforced_and_real_errors_are_not_hidden(self):
        self.assertFalse(kt.run_until(["-c", "import time; time.sleep(30)"], time.time() + 1))
        self.assertFalse(kt.run_until(["-c", "pass"], time.time() - 1))
        with self.assertRaises(subprocess.CalledProcessError):
            kt.run_until(["-c", "raise SystemExit(3)"], time.time() + 30)

    def test_unprepared_dataset_is_refused(self):
        marker = self.input / "datasets/someone/cards" / sync.MARKER
        info = json.loads(marker.read_text())
        info["sides"]["Front"]["ready_to_train"] = False
        write(marker, info)
        with self.assertRaisesRegex(SystemExit, "notebook 02"):
            self.main()


if __name__ == "__main__":
    unittest.main()
