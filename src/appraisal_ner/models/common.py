"""Helpers shared by the model back-ends."""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..data import infer_labels, read_jsonl


def resolve_labels(cfg: Config) -> list[str]:
    """Label inventory from the config, else inferred from the training file."""
    if cfg.data.labels:
        return [label.lower() for label in cfg.data.labels]
    if not cfg.data.train:
        raise ValueError("set data.labels or data.train so the label set can be determined")
    return infer_labels(read_jsonl(cfg.data.train))


def checkpoint_dir(cfg: Config) -> str:
    return cfg.model.checkpoint or str(Path(cfg.output_dir) / "final")


def training_args_kwargs(cfg: Config) -> dict:
    """Arguments common to every Hugging Face ``TrainingArguments`` we construct."""
    t = cfg.train
    return {
        "output_dir": str(Path(cfg.output_dir) / "checkpoints"),
        "num_train_epochs": t.epochs,
        "learning_rate": t.learning_rate,
        "per_device_train_batch_size": t.batch_size,
        "per_device_eval_batch_size": t.eval_batch_size,
        "weight_decay": t.weight_decay,
        "warmup_ratio": t.warmup_ratio,
        "gradient_accumulation_steps": t.gradient_accumulation_steps,
        "bf16": t.mixed_precision == "bf16",
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "logging_steps": 25,
        "seed": cfg.seed,
        "report_to": "none",
    }
