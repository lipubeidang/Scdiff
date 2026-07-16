"""Lightweight structural checks for the isolated SCDIFF package."""

from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def require(relative: str) -> Path:
    path = ROOT / relative
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def classes(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}


def main() -> None:
    required = [
        "src/models/NsDiff.py",
        "src/experiments/NsDiff.py",
        "src/layer/terminal_adapter.py",
        "src/layer/exposure_response_alignment.py",
        "tools/train_exposure_response_alignment.py",
        "tools/eval_pridge_nsr.py",
        "configs/nsdiff.yml",
        "configs/etth1_pridge_nsr.json",
        "data/ETTh1/ETTh1.csv",
    ]
    for relative in required:
        require(relative)

    if "PriorTerminalBridge" not in classes(require("src/layer/terminal_adapter.py")):
        raise AssertionError("PriorTerminalBridge is missing")
    if "ExposureResponseAdapter" not in classes(
        require("src/layer/exposure_response_alignment.py")
    ):
        raise AssertionError("ExposureResponseAdapter is missing")

    config = json.loads(
        require("configs/etth1_pridge_nsr.json").read_text(encoding="utf-8")
    )
    assert config["pridge"]["mode"] == "distributional"
    assert config["nsr"]["train_start"] == "exact"
    forbidden = {"PST", "SSSC", "context_center_transport"}
    assert forbidden.issubset(set(config["disabled_modules"]))

    print("SCDIFF scaffold verification passed")
    print(f"ETTh1 bytes: {require('data/ETTh1/ETTh1.csv').stat().st_size}")
    print("PRIDGE: PriorTerminalBridge")
    print("NSR: ExposureResponseAdapter")


if __name__ == "__main__":
    main()
