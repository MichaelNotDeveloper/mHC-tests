from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def find_project_root(start: Path) -> Path:
    current = start.resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise FileNotFoundError(f"Could not find pyproject.toml above {start}")


def load_experiment_config(config_path: str | Path) -> DictConfig:
    config_path = Path(config_path).resolve()
    project_root = find_project_root(config_path)
    experiment_cfg = OmegaConf.load(config_path)

    fragments: list[DictConfig] = []
    for key in ("base_config", "data_config", "trainer_config", "model_config"):
        fragment_path = experiment_cfg.get(key)
        if fragment_path is None:
            continue
        fragments.append(OmegaConf.load(project_root / fragment_path))

    merged = OmegaConf.merge(*fragments, experiment_cfg)
    merged.project_root = str(project_root)
    merged.config_path = str(config_path)
    output_root = Path(str(merged.output_root))
    merged.output_dir = str((project_root / output_root / merged.experiment.name).resolve())
    return merged

