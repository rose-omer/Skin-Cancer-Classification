"""Checkpoint dosya adları ve `config.json` okuma/yazma. torch gerektirmez.

ONNX demosu (Render) bu modülü torch kurmadan yükler.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from skinlesion.errors import CheckpointNotFoundError

WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
OOD_FILE = "ood.npz"
ONNX_FILE = "model.onnx"
METRICS_FILE = "metrics.json"


@dataclass
class CheckpointConfig:
    """Checkpoint ile gelen çıkarım ayarları. `config.json` olarak saklanır."""

    model_name: str
    img_size: int
    mean: list[float]
    std: list[float]
    threshold: float = 0.5
    temperature: float = 1.0
    target_sensitivity: float = 0.90
    band_low: float = 0.3
    band_high: float = 0.7
    info: dict[str, Any] = field(default_factory=dict)


def write_checkpoint_config(cfg: CheckpointConfig, out_dir: str | Path) -> None:
    path = Path(out_dir) / CONFIG_FILE
    path.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")


def read_checkpoint_config(ckpt_dir: str | Path) -> CheckpointConfig:
    path = Path(ckpt_dir) / CONFIG_FILE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CheckpointNotFoundError(f"Checkpoint config'i yok: {path}") from exc
    return CheckpointConfig(**raw)
