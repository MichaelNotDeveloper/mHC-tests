from __future__ import annotations

import argparse
from pathlib import Path

from modular_hc.config import load_experiment_config
from modular_hc.training.experiment import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the experiment config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config)
    run_experiment(cfg)


if __name__ == "__main__":
    main()

