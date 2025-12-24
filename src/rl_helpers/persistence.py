"""Utilities for saving experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


class RunManager:
    """Helper that manages run folders, configs, and checkpoints."""

    def __init__(
        self, root_dir: str | Path = "runs", run_name: str | None = None
    ) -> None:
        self.root_dir = Path(root_dir)
        self.run_dir = self.root_dir / (run_name or self._default_name())
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.run_dir / "config.json"

    def _default_name(self) -> str:
        from datetime import datetime

        return datetime.utcnow().strftime("%Y%m%d-%H%M%S")

    def save_config(self, config: dict[str, Any]) -> Path:
        with self.config_path.open("w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        return self.config_path

    def load_config(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {}
        with self.config_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        step: int = 0,
        name: str = "checkpoint.pt",
        **metadata: Any,
    ) -> Path:
        payload: dict[str, Any] = {
            "step": step,
            "model_state": model.state_dict(),
            "metadata": metadata,
        }
        if optimizer is not None:
            payload["optimizer_state"] = optimizer.state_dict()
        checkpoint_path = self.run_dir / name
        torch.save(payload, checkpoint_path)
        return checkpoint_path

    def load_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        path: str | Path | None = None,
    ) -> dict[str, Any]:
        checkpoint_path = (
            Path(path) if path is not None else self.run_dir / "checkpoint.pt"
        )
        payload = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(payload["model_state"])
        if optimizer is not None and "optimizer_state" in payload:
            optimizer.load_state_dict(payload["optimizer_state"])
        return payload
