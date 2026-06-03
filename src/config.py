from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str) -> dict[str, Any]:
    root_dir = Path(__file__).resolve().parent.parent
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root_dir / config_file

    with config_file.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    paths = config.setdefault("paths", {})
    dataset_root = Path(paths.get("dataset_root", "dataset"))
    run_root = Path(paths.get("run_root", "run"))

    if not dataset_root.is_absolute():
        dataset_root = root_dir / dataset_root
    if not run_root.is_absolute():
        run_root = root_dir / run_root

    paths["project_root"] = str(root_dir)
    paths["config_path"] = str(config_file)
    paths["dataset_root"] = str(dataset_root)
    paths["run_root"] = str(run_root)
    return config
