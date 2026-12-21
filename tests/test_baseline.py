"""Verify Phase 2E preparation/export with generated data and fake models, never real training."""

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import os
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zipfile

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.baseline_dataset import build_baseline, package_baseline, unpack_bundle, validate_baseline, write_json
from factoryshield.baseline_training import (
    AUTHORIZATION, disable_external_logging, export_results, plot_confusion, plot_loss_curves, read_loss_history, require_cuda, run_gpu_baseline,
)
from factoryshield.dataset import image_fingerprints, validate_prepared
from factoryshield.quality_review import clipping_proposal


class BaselineTests(unittest.TestCase):
    """Bind verified rounding fixes and new baseline artifacts to a tiny immutable source ZIP."""

    def setUp(self) -> None:
        """Create four source fixture images with target/PPE labels and one verified numerical flag."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.root = self.directory / "source"
        self.audit, self.quality = self.directory / "audit", self.directory / "quality"
        self.audit.mkdir()
        self.quality.mkdir()
        self.names = ["helmet", "gloves", "vest", "boots", "goggles", "Person", "no_helmet", "no_goggle", "no_gloves", "no_boots", "forklift", "no_vest"]
        records = []
        generator = np.random.default_rng(42)
        flagged = "5 0.5 0.85 0.2 0.30001"
        for index in range(1, 5):
            split = "train" if index <= 2 else "val"
            image = self.root / "images" / split / f"{index}.png"
            label = self.root / "labels" / split / f"{index}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            self.assertTrue(cv2.imwrite(str(image), generator.integers(0, 256, (80, 100, 3), dtype=np.uint8)))
            text = (flagged if index == 1 else "5 0.25 0.5 0.2 0.4") + "\n10 0.75 0.5 0.2 0.4\n0 0.5 0.2 0.1 0.1\n"
            label.write_text(text, encoding="utf-8")
            pixels, perceptual = image_fingerprints(image)
            records.append({"index": index, "split": split, "image": image.relative_to(self.root).as_posix(),
                            "sha256": file_sha256(image), "pixels_sha256": pixels, "phash": perceptual})
        (self.root / "LICENSE.txt").write_text("Generated unit-test fixture, not public imagery", encoding="utf-8")
        self.archive = self.directory / "source.zip"
        with zipfile.ZipFile(self.archive, "w") as target:
            for path in self.root.rglob("*"):
                if path.is_file():
                    target.write(path, "source/" + path.relative_to(self.root).as_posix())
        write_json(self.audit / "audit.json", {"fixture": True})
        write_json(self.audit / "image_records.json", records)
        self.flags = [{"flag_id": 1, "image": records[0]["image"], "line": 1,
                       "source_label_sha256": file_sha256(self.root / "labels/train/1.txt"),
                       **clipping_proposal(flagged)}]
        write_json(self.quality / "flags.json", self.flags)
        self.review = self.directory / "review.json"
        write_json(self.review, {"source_archive_sha256": file_sha256(self.archive),
                                "audit_sha256": file_sha256(self.audit / "audit.json"),
                                "records_sha256": file_sha256(self.audit / "image_records.json"),
                                "flag_review": {"reviewed_flag_id_ranges_inclusive": [[1, 1]]}})
        self.config = {"root": self.root, "archive": self.archive, "archive_sha256": file_sha256(self.archive),
                       "source_names": self.names, "expected_images": 4, "perceptual_distance": 6,
                       "source_url": "https://example.invalid/test-fixture"}
        self.weights = self.directory / "yolo11n.pt"
        self.weights.write_bytes(b"fake weights for mocked training only")
        self.recipe = json.loads(Path("configs/phase2e_baseline.json").read_text(encoding="utf-8"))
        self.recipe.update({"expected_flags": 1, "exclude_indices": {"4": "fixture unresolved image"},
                            "related_asset_indices": [1, 2], "pretrained_sha256": file_sha256(self.weights)})
        self.recipe_path = self.directory / "recipe.json"
        write_json(self.recipe_path, self.recipe)
        self.output = self.directory / "baseline"

    def build(self) -> dict:
        """Build only the fixture derivative, never load a model."""
        return build_baseline(self.config, self.audit, self.quality, self.review, self.recipe, self.output)

    def write_history(self, path: Path, epochs: int = 30) -> None:
        """Write explicitly synthetic unit-test losses to exercise chart/export plumbing."""
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = ["epoch"] + [f"{split}/{loss}_loss" for split in ("train", "val") for loss in ("box", "cls", "dfl")]
        with path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=keys)
            writer.writeheader()
            for epoch in range(1, epochs + 1):
                writer.writerow({key: epoch if key == "epoch" else 1 / epoch for key in keys})

    def test_derivative_preserves_raw_and_logs_all_changes(self) -> None:
        """Map two classes, omit PPE, log the one numerical fix and quarantine without editing raw bytes."""
        before = {str(path): file_sha256(path) for path in self.root.rglob("*") if path.is_file()}
        result = self.build()
        self.assertEqual(result["split_images"], {"train": 2, "val": 1})
        self.assertEqual(result["split_instances"]["train"], {"person": 2, "forklift": 2})
        self.assertEqual(len(result["verified_numerical_corrections"]), 1)
        self.assertEqual(len(result["exclusions"]), 1)
        self.assertTrue(all(record["origin"] == "unknown" for record in result["files"]))
        self.assertFalse(result["independent_test_available"])
        self.assertEqual(before, {str(path): file_sha256(path) for path in self.root.rglob("*") if path.is_file()})
        self.assertEqual(len((self.output / "labels/train/1.txt").read_text().splitlines()), 2)
        self.assertFalse((self.output / "images/val/4.png").exists())
        with self.assertRaises(ValueError):
            validate_prepared(self.output / "data.yaml")

    def test_unverified_or_changed_corrections_fail_before_copy(self) -> None:
        """Reject a proposed semantic edit masquerading as the verified numerical correction."""
        self.flags[0]["proposed"] = "5 0.1 0.1 0.1 0.1"
        write_json(self.quality / "flags.json", self.flags)
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.output.exists())

    def test_changed_labels_support_or_foreign_yaml_fail(self) -> None:
        """Do not permit tampered annotations, provenance evidence or auto-downloading YAML."""
        self.build()
        path = self.output / "labels/train/1.txt"
        original = path.read_bytes()
        path.write_text("", encoding="utf-8")
        with self.assertRaises(ValueError):
            validate_baseline(self.output)
        path.write_bytes(original)
        data = json.loads((self.output / "data.yaml").read_text())
        data["download"] = "https://example.invalid/large.zip"
        write_json(self.output / "data.yaml", data)
        with self.assertRaises(ValueError):
            validate_baseline(self.output)

    def test_package_roundtrip_requires_external_identity_and_new_destination(self) -> None:
        """Package tiny local inputs, verify safe extraction and refuse wrong hashes/overwrites."""
        self.build()
        archive = self.directory / "bundle.zip"
        package = package_baseline(self.output, self.recipe_path, self.weights, archive)
        repeated = package_baseline(self.output, self.recipe_path, self.weights, self.directory / "repeat.zip")
        self.assertEqual(package["archive_sha256"], repeated["archive_sha256"])
        destination = self.directory / "cloud"
        with self.assertRaises(ValueError):
            unpack_bundle(archive, destination, "wrong")
        extracted = unpack_bundle(archive, destination, package["archive_sha256"])
        self.assertTrue((extracted / "weights/yolo11n.pt").is_file())
        self.assertEqual(validate_baseline(extracted / "dataset")["split_images"], {"train": 2, "val": 1})
        with self.assertRaises(FileExistsError):
            unpack_bundle(archive, destination, package["archive_sha256"])

    def test_known_asset_group_cannot_cross_partitions(self) -> None:
        """Refuse to call detectable related-asset leakage a valid preliminary split."""
        result = self.build()
        result["files"][-1]["known_related_group"] = result["files"][0]["known_related_group"]
        write_json(self.output / "manifest.json", result)
        with self.assertRaises(ValueError):
            validate_baseline(self.output)

    def test_escaping_zip_is_rejected_even_with_matching_hash(self) -> None:
        """Reject traversal independently from the supplied archive identity."""
        archive = self.directory / "unsafe.zip"
        with zipfile.ZipFile(archive, "w") as target:
            target.writestr("../escaped.txt", "unsafe")
        with self.assertRaises(ValueError):
            unpack_bundle(archive, self.directory / "unsafe-out", file_sha256(archive))

    def test_cpu_or_missing_acknowledgment_never_loads_model(self) -> None:
        """Fail before all model APIs when authorization is absent or CUDA is unavailable."""
        with patch("factoryshield.baseline_training.load_model") as loader:
            with self.assertRaises(PermissionError):
                run_gpu_baseline(Path("unused"), self.directory / "run", "", True)
            with patch("torch.cuda.is_available", return_value=False):
                with self.assertRaises(RuntimeError):
                    run_gpu_baseline(Path("unused"), self.directory / "run", AUTHORIZATION, True)
        loader.assert_not_called()

    def test_synthetic_loss_and_confusion_charts_are_decodable(self) -> None:
        """Exercise plot rendering with synthetic fixture numbers, not claimed research results."""
        self.write_history(self.directory / "results.csv")
        history = read_loss_history(self.directory / "results.csv")
        plot_loss_curves(history, self.directory / "curves.png")
        plot_confusion(np.eye(3), self.directory / "confusion.png")
        self.assertIsNotNone(cv2.imread(str(self.directory / "curves.png")))
        self.assertIsNotNone(cv2.imread(str(self.directory / "confusion.png")))
        with self.assertRaises(ValueError):
            plot_confusion(np.zeros((2, 2)), self.directory / "bad.png")
        (self.directory / "bad.csv").write_text("epoch,loss\n1,nan\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            read_loss_history(self.directory / "bad.csv")

    def test_mock_gpu_training_evaluates_and_exports_real_fixture_files(self) -> None:
        """Verify 30-epoch wiring, no eval augmentation and export using fake models/checkpoint bytes."""
        self.build()
        bundle = self.directory / "bundle-root"
        bundle.mkdir()
        import shutil

        shutil.copytree(self.output, bundle / "dataset")
        (bundle / "weights").mkdir()
        shutil.copyfile(self.weights, bundle / "weights/yolo11n.pt")
        shutil.copyfile(self.recipe_path, bundle / "training_recipe.json")
        write_json(bundle / "bundle_manifest.json", {"members": {"training_recipe.json": file_sha256(self.recipe_path)},
                   "dataset_manifest_sha256": file_sha256(bundle / "dataset/manifest.json")})
        output = self.directory / "run"
        run = output / "training/yolo11n_baseline_seed42"
        model, evaluated = MagicMock(), MagicMock()
        model.task, evaluated.task, evaluated.names = "detect", "detect", {0: "person", 1: "forklift"}

        def fake_train(**parameters) -> None:
            """Produce only synthetic fixture output files, with no neural-network operations."""
            self.assertEqual(parameters["epochs"], 30)
            self.assertEqual(parameters["device"], "cuda:0")
            self.assertEqual(parameters["batch"], 4)
            self.assertEqual(parameters["save_period"], 5)
            (run / "weights").mkdir(parents=True)
            (run / "weights/best.pt").write_bytes(b"fake unit-test checkpoint")
            (run / "weights/last.pt").write_bytes(b"fake unit-test last")
            self.write_history(run / "results.csv")

        model.train.side_effect = fake_train
        box = SimpleNamespace(ap_class_index=[0, 1], mp=0.5, mr=0.5, map50=0.5, map=0.25,
                              class_result=MagicMock(return_value=(0.5, 0.5, 0.5, 0.25)))
        evaluated.val.return_value = SimpleNamespace(box=box, confusion_matrix=SimpleNamespace(matrix=np.eye(3)))
        with patch("factoryshield.baseline_training.require_cuda", return_value={}), \
                patch("factoryshield.baseline_training.disable_external_logging"), \
                patch("factoryshield.baseline_training.configure_runtime"), \
                patch("torch.cuda.empty_cache"), \
                patch("factoryshield.baseline_training.load_model", side_effect=[model, evaluated]):
            report = run_gpu_baseline(bundle, output, AUTHORIZATION, True)
        self.assertTrue(report["preliminary"])
        self.assertFalse(evaluated.val.call_args.kwargs["augment"])
        self.assertEqual(evaluated.val.call_args.kwargs["split"], "val")
        self.assertTrue((output / "factoryshield_phase2e_results.zip").is_file())
        self.assertEqual((output / "export/best.pt").read_bytes(), b"fake unit-test checkpoint")
        self.assertTrue((output / "export/per_class_metrics.csv").is_file())

    def test_remote_integrations_and_telemetry_are_disabled(self) -> None:
        """Disable uploader settings in a fake runtime without touching local user settings or making network calls."""
        settings = {"api_key": "", "sync": True, "wandb": True}
        events = SimpleNamespace(enabled=True)
        modules = {"ultralytics.utils": SimpleNamespace(SETTINGS=settings),
                   "ultralytics.utils.events": SimpleNamespace(events=events)}
        with patch.dict(os.environ, {"ULTRALYTICS_API_KEY": ""}), patch.dict(sys.modules, modules):
            disable_external_logging()
        self.assertFalse(events.enabled)
        self.assertFalse(any(settings[key] for key in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")))

    def test_inherited_cloud_credentials_are_rejected(self) -> None:
        """Refuse an authenticated runtime rather than silently uploading training checkpoints."""
        with patch.dict(os.environ, {"ULTRALYTICS_API_KEY": "synthetic-unit-test-key"}):
            with self.assertRaises(RuntimeError):
                disable_external_logging()

    def test_no_best_checkpoint_means_no_fake_export(self) -> None:
        """Refuse to export pretrained or nonexistent weights as a completed trained detector."""
        with self.assertRaises(ValueError):
            export_results(self.directory / "missing", {}, self.directory, self.directory / "export")

    def test_new_notebook_defaults_perform_no_work(self) -> None:
        """Run every default code cell without installation, data extraction, model load or training."""
        notebook = json.loads(Path("notebooks/factoryshield_phase2e_baseline_colab.ipynb").read_text(encoding="utf-8"))
        namespace = {}
        with patch("subprocess.run") as run, patch("factoryshield.baseline_training.run_gpu_baseline") as train, \
                redirect_stdout(io.StringIO()):
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    self.assertIsNone(cell["execution_count"])
                    self.assertEqual(cell["outputs"], [])
                    exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
        run.assert_not_called()
        train.assert_not_called()
        self.assertEqual(namespace["TRAINING_AUTHORIZATION"], "")


if __name__ == "__main__":
    unittest.main()
