"""YAML experiment configuration with strict (unknown-key-rejecting) validation."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .schema import DEFAULT_LABEL_DEFINITIONS

APPROACHES = ("t5", "bert", "llm")


class ConfigError(ValueError):
    """Raised for invalid configuration files."""


@dataclass
class DataConfig:
    train: str = ""
    validation: str = ""
    test: str = ""
    labels: list[str] | None = None  # inferred from the training file when omitted


@dataclass
class ModelConfig:
    name: str = "t5-small"
    checkpoint: str | None = None  # fine-tuned model dir; defaults to <output_dir>/final
    task_prefix: str = "extract appraisal: "
    max_source_length: int = 256
    max_target_length: int = 256
    num_beams: int = 4


@dataclass
class TrainConfig:
    epochs: int = 10
    learning_rate: float = 3e-4
    batch_size: int = 16
    eval_batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    gradient_accumulation_steps: int = 1
    mixed_precision: str = "no"  # "no" or "bf16" (fp16 is unstable for T5)
    early_stopping_patience: int = 3  # 0 disables


@dataclass
class LLMConfig:
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    k_shots: int = 8
    max_new_tokens: int = 256
    label_definitions: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_LABEL_DEFINITIONS)
    )


@dataclass
class Config:
    approach: str = "t5"
    seed: int = 13
    output_dir: str = "outputs/t5-small"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        raw = dict(raw)
        sections = {
            "data": DataConfig,
            "model": ModelConfig,
            "train": TrainConfig,
            "llm": LLMConfig,
        }
        built = {
            name: _construct(kind, raw.pop(name, {}) or {}, name)
            for name, kind in sections.items()
        }
        _reject_unknown(cls, raw, "top level")
        cfg = cls(**raw, **built)
        if cfg.approach not in APPROACHES:
            raise ConfigError(f"approach must be one of {APPROACHES}, got {cfg.approach!r}")
        if cfg.train.mixed_precision not in ("no", "bf16"):
            raise ConfigError("train.mixed_precision must be 'no' or 'bf16'")
        return cfg


def _reject_unknown(kind: type, raw: dict[str, Any], where: str) -> None:
    unknown = set(raw) - {f.name for f in fields(kind)}
    if unknown:
        raise ConfigError(f"unknown key(s) in {where}: {sorted(unknown)}")


def _construct(kind: type, raw: dict[str, Any], where: str):
    if not isinstance(raw, dict):
        raise ConfigError(f"section {where!r} must be a mapping")
    _reject_unknown(kind, raw, where)
    return kind(**raw)


def load_config(path: str | Path) -> Config:
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return Config.from_dict(raw)
