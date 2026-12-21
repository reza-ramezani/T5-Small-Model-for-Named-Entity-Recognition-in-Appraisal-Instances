"""Fine-tune and run a sequence-to-sequence model (T5 by default) as a span extractor.

Spans are generated as ``label = text ; label = text`` (see :mod:`appraisal_ner.linearize`)
and aligned back to character offsets, so the output is directly comparable to the
token-classification and LLM baselines.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from ..config import Config
from ..data import Example, Span, read_jsonl
from ..linearize import align_spans, delinearize, linearize
from ..utils import get_logger, set_seed
from .common import checkpoint_dir, resolve_labels, training_args_kwargs

log = get_logger(__name__)


class LinearizedDataset(Dataset):
    """Tokenised (source, linearised-target) pairs; padding is left to the collator."""

    def __init__(self, examples: Sequence[Example], tokenizer, cfg: Config) -> None:
        m = cfg.model
        sources = [m.task_prefix + ex.text for ex in examples]
        targets = [linearize(ex) for ex in examples]
        src = tokenizer(sources, max_length=m.max_source_length, truncation=True)
        tgt = tokenizer(text_target=targets, max_length=m.max_target_length, truncation=True)
        self.input_ids = src["input_ids"]
        self.attention_mask = src["attention_mask"]
        self.labels = tgt["input_ids"]
        n_cut_src = sum(len(x) >= m.max_source_length for x in self.input_ids)
        n_cut_tgt = sum(len(x) >= m.max_target_length for x in self.labels)
        if n_cut_src or n_cut_tgt:
            log.warning(
                "truncated %d source and %d target sequences; consider raising max lengths",
                n_cut_src,
                n_cut_tgt,
            )

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def train(cfg: Config) -> Path:
    """Fine-tune on ``data.train``, select by validation loss, save to ``<output_dir>/final``."""
    set_seed(cfg.seed)
    train_ex = read_jsonl(cfg.data.train)
    val_ex = read_jsonl(cfg.data.validation)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model.name)

    args = Seq2SeqTrainingArguments(**training_args_kwargs(cfg))
    callbacks = []
    if cfg.train.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(cfg.train.early_stopping_patience))
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=LinearizedDataset(train_ex, tokenizer, cfg),
        eval_dataset=LinearizedDataset(val_ex, tokenizer, cfg),
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    trainer.train()
    final = Path(cfg.output_dir) / "final"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(str(final))
    log.info("saved fine-tuned model to %s", final)
    return final


@torch.inference_mode()
def predict(cfg: Config, examples: Sequence[Example]) -> list[list[Span]]:
    """Generate and align spans for ``examples``."""
    labels = set(resolve_labels(cfg))
    path = checkpoint_dir(cfg)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSeq2SeqLM.from_pretrained(path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    predictions: list[list[Span]] = []
    unaligned = invalid = 0
    bs = cfg.train.eval_batch_size
    for i in range(0, len(examples), bs):
        batch = examples[i : i + bs]
        enc = tokenizer(
            [cfg.model.task_prefix + ex.text for ex in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.model.max_source_length,
        ).to(device)
        out = model.generate(
            **enc,
            max_new_tokens=cfg.model.max_target_length,
            num_beams=cfg.model.num_beams,
        )
        decoded_batch = tokenizer.batch_decode(out, skip_special_tokens=True)
        for ex, decoded in zip(batch, decoded_batch, strict=True):
            aligned = align_spans(ex.text, delinearize(decoded), labels)
            predictions.append(aligned.spans)
            unaligned += aligned.unaligned
            invalid += aligned.invalid_label
    log.info(
        "generated spans for %d documents (%d unalignable strings, %d unknown labels dropped)",
        len(examples),
        unaligned,
        invalid,
    )
    return predictions
