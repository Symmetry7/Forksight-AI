"""Plan explicit, local-only YOLO11n/s fine-tuning without starting work by default."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random

import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.dataset import validate_prepared
from factoryshield.detection import MODEL_PRESETS, load_model, resolve_device


def environment_details() -> dict:
    """Record Python/platform and package versions with every planned or executed experiment."""
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in
                         ("torch", "torchvision", "ultralytics", "numpy", "opencv-python")}}


def configure_runtime(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch and request deterministic execution where supported."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_training_plan(config_path: Path, model_name: str, device: str | None = None) -> dict:
    """Build identical nano/small training settings and report missing audited local artifacts."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if model_name not in MODEL_PRESETS:
        raise ValueError("Fine-tuning supports yolo11n and yolo11s.")
    if (config["epochs"] < 1 or config["batch"] < 1 or config["image_size"] < 32
            or config["image_size"] % 32 or config["seed"] < 0 or config["patience"] < 0):
        raise ValueError("Invalid epochs, batch, image size, seed, or patience.")
    data = (config_path.parent / config["data"]).resolve()
    weights = (config_path.parent / config["weights_root"] / MODEL_PRESETS[model_name]).resolve()
    project = (config_path.parent / config["project"]).resolve()
    blocked = []
    dataset_hash = None
    distributions = None
    if not data.is_file():
        blocked.append("The reviewed, prepared local dataset does not exist yet.")
    else:
        manifest = validate_prepared(data)
        dataset_hash = file_sha256(data.parent / "manifest.json")
        distributions = manifest["split_instances"]
    if not weights.is_file():
        blocked.append(f"Local pretrained weights are missing: {weights}")
    parameters = {key: config[key] for key in
                  ("seed", "epochs", "batch", "patience", "optimizer", "lr0", "lrf",
                   "mosaic", "close_mosaic", "fliplr", "hsv_h", "hsv_s", "hsv_v")}
    parameters.update({"data": str(data), "imgsz": config["image_size"],
                       "device": device or config["device"], "workers": 0,
                       "deterministic": True, "amp": False, "cache": False,
                       "pretrained": True, "resume": False, "val": True, "plots": True,
                       "mixup": 0.0, "copy_paste": 0.0, "flipud": 0.0, "degrees": 0.0,
                       "project": str(project), "name": f"{model_name}_seed{config['seed']}",
                       "exist_ok": False})
    return {"action": "fine_tuning_plan", "training_started": False,
            "model": model_name, "weights": str(weights), "parameters": parameters,
            "blocked": blocked, "dataset_manifest_sha256": dataset_hash,
            "weights_sha256": file_sha256(weights) if weights.is_file() else None,
            "recipe_sha256": file_sha256(config_path), "split_instances": distributions,
            "environment": environment_details()}


def execute_training(plan: dict) -> None:
    """Fine-tune only explicitly requested, verified local data/weights and retain provenance."""
    if plan["blocked"]:
        raise ValueError("; ".join(plan["blocked"]))
    parameters = dict(plan["parameters"])
    run_path = Path(parameters["project"]) / parameters["name"]
    if run_path.exists():
        raise FileExistsError(f"Run already exists; select a new experiment recipe: {run_path}")
    manifest = Path(parameters["data"]).parent / "manifest.json"
    validate_prepared(Path(parameters["data"]))
    if (file_sha256(manifest) != plan["dataset_manifest_sha256"]
            or file_sha256(Path(plan["weights"])) != plan["weights_sha256"]):
        raise ValueError("Dataset or weights changed after planning.")
    configure_runtime(parameters["seed"])
    parameters["device"] = resolve_device(parameters["device"])
    model = load_model(plan["weights"])
    if model.task != "detect":
        raise ValueError("Fine-tuning requires detection weights.")
    model.train(**parameters)
    run_path.mkdir(parents=True, exist_ok=True)
    record = dict(plan, training_started=True, parameters=parameters)
    (run_path / "factoryshield_experiment.json").write_text(
        json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Print a reproducible plan; training needs a separate explicit --execute invocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fine_tuning.json"))
    parser.add_argument("--model", choices=sorted(MODEL_PRESETS), default="yolo11n")
    parser.add_argument("--device", help="override the recipe device, e.g. cpu or cuda:0")
    parser.add_argument("--execute", action="store_true", help="actually fine-tune audited local data")
    args = parser.parse_args(argv)
    try:
        plan = build_training_plan(args.config, args.model, args.device)
        print(json.dumps(plan, indent=2, allow_nan=False))
        if args.execute:
            execute_training(plan)
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"Fine-tuning stopped: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
