"""Keep model experiments offline without coupling inference tools to training orchestration."""

import os


def disable_external_logging() -> None:
    """Disable telemetry/remote integrations and reject cloud credentials before loading local weights."""
    if os.environ.get("ULTRALYTICS_API_KEY"):
        raise RuntimeError("Use a fresh unauthenticated runtime; automatic cloud artifact upload is forbidden.")
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics.utils import SETTINGS

    if SETTINGS.get("api_key"):
        raise RuntimeError("Use a fresh unauthenticated Ultralytics runtime; do not enable cloud sync.")
    SETTINGS.update({key: False for key in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")})
    from ultralytics.utils.events import events

    events.enabled = False
