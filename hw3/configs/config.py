import argparse
from pathlib import Path

import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if config["model"]["name"] != "create_best_model":
        raise ValueError("Unsupported model architecture")

    return config


def project_path(path: str | Path) -> Path:
    return PROJECT_ROOT / path


def get_data_root(config: dict, override: Path | None = None) -> Path:
    return override if override is not None else project_path(config["data"]["root"])


def get_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            name = "xpu"
        else:
            name = "cpu"

    return torch.device(name)


def create_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/final.yaml")
    parser.add_argument("--data", type=Path, help="Directory containing train/, test/ and sample_submission.csv")
    parser.add_argument("--weights", type=Path, help="Override the weights path")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "xpu"])
    return parser
