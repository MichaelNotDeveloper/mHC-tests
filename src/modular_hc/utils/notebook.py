from __future__ import annotations

from pathlib import Path

from modular_hc.config import load_experiment_config


def load_config_from_repo(repo_root: str | Path, relative_config_path: str):
    repo_root = Path(repo_root).resolve()
    return load_experiment_config(repo_root / relative_config_path)

