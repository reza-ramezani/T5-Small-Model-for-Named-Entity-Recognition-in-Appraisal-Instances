"""BERT-style token-classification baseline (BIO tagging over word-pieces).

Requires a *fast* tokenizer (offset mappings). Documents longer than
``model.max_source_length`` tokens are truncated; a warning reports how many.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from ..config import Config
from ..data import Example, Span, read_jsonl
from ..utils import get_logger, set_seed
from .bio import bio_label_set, decode_tags, tag_tokens
from .common import checkpoint_dir, resolve_labels, training_args_kwargs

log = get_logger(__name__)


class TokenTaggingDataset(Dataset):
    def __init__(
        self,
        examples: Sequence[Example],
        tokenizer,
        label2id: dict[str, int],
        max_length: int,
    ) -> None:
        self.items: list[dict[str, list[int]]] = []
        truncated = 0
        for ex in examples:
            enc = tokenizer(
                ex.text, truncation=True, max_length=max_length, return_offsets_mapping=True
            )
            tags = tag_tokens(ex.text, ex.spans, enc["offset_mapping"])
            self.items.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "labels": [-100 if t is None else label2id[t] for t in tags],
                }
            )
            truncated += len(enc["input_ids"]) >= max_length
        if truncated:
            log.warning("%d documents reached max_source_length and were truncated", truncated)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.items[idx]


def train(cfg: Config) -> Path:
    set_seed(cfg.seed)
    labels = resolve_labels(cfg)
    tag_names = bio_label_set(labels)
    label2id = {t: i for i, t in enumerate(tag_names)}
    id2label = dict(enumerate(tag_names))

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        cfg.model.name, num_labels=len(tag_names), id2label=id2label, label2id=label2id
    )
    max_len = cfg.model.max_source_length
    trainer = Trainer(
        model=model,
        args=TrainingArguments(**training_args_kwargs(cfg)),
        train_dataset=TokenTaggingDataset(read_jsonl(cfg.data.train), tokenizer, label2id, max_len),
        eval_dataset=TokenTaggingDataset(
            read_jsonl(cfg.data.validation), tokenizer, label2id, max_len
        ),
        data_collator=DataCollatorForTokenClassification(tokenizer),
        processing_class=tokenizer,
        callbacks=(
            [EarlyStoppingCallback(cfg.train.early_stopping_patience)]
            if cfg.train.early_stopping_patience > 0
            else []
        ),
    )
    trainer.train()
    final = Path(cfg.output_dir) / "final"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(str(final))
    log.info("saved fine-tuned model to %s", final)
    return final


@torch.inference_mode()
def predict(cfg: Config, examples: Sequence[Example]) -> list[list[Span]]:
    path = checkpoint_dir(cfg)
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    id2label = model.config.id2label

    predictions: list[list[Span]] = []
    bs = cfg.train.eval_batch_size
    for i in range(0, len(examples), bs):
        batch = examples[i : i + bs]
        enc = tokenizer(
            [ex.text for ex in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.model.max_source_length,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping").tolist()
        logits = model(**enc.to(device)).logits
        pred_ids = logits.argmax(-1).tolist()
        mask = enc["attention_mask"].tolist()
        for ex, offs, ids, m in zip(batch, offsets, pred_ids, mask, strict=True):
            keep = [j for j, flag in enumerate(m) if flag]
            tags = [id2label[ids[j]] for j in keep]
            predictions.append(decode_tags(ex.text, [tuple(offs[j]) for j in keep], tags))
    return predictions
