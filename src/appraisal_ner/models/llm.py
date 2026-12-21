"""Few-shot prompting baseline with a local instruction-tuned causal LM.

Demonstrations are the ``k`` nearest training documents by TF-IDF cosine similarity (a
standard retrieval-based in-context learning setup), ordered so the most similar one sits
closest to the query. The model answers with a JSON list of ``{"text", "label"}`` objects
that is parsed defensively and aligned to character offsets exactly like the T5 output.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from ..config import Config
from ..data import Example, Span, read_jsonl
from ..linearize import align_spans, items_from_spans
from ..schema import DEFAULT_LABEL_DEFINITIONS
from ..utils import get_logger, set_seed
from .common import resolve_labels

log = get_logger(__name__)

SYSTEM_TEMPLATE = (
    "You annotate text with Appraisal Theory categories (Martin & White, 2005). "
    "Extract every span that realises one of the categories below. "
    "Spans must be copied verbatim from the text, must not overlap, and each gets exactly one "
    "label.\n\nCategories:\n{definitions}\n\n"
    'Answer with a JSON list only, e.g. [{{"text": "...", "label": "..."}}]. '
    "Answer [] if the text contains no such span."
)


def build_system_prompt(labels: Sequence[str], definitions: Mapping[str, str]) -> str:
    lines = []
    for label in labels:
        gloss = definitions.get(label) or DEFAULT_LABEL_DEFINITIONS.get(label, "")
        lines.append(f"- {label}: {gloss}" if gloss else f"- {label}")
    return SYSTEM_TEMPLATE.format(definitions="\n".join(lines))


def _answer_json(text: str, spans: Sequence[Span]) -> str:
    return json.dumps(
        [{"text": t, "label": lab} for lab, t in items_from_spans(text, spans)],
        ensure_ascii=False,
    )


def build_messages(
    system_prompt: str, shots: Sequence[Example], query: str
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt}]
    for shot in shots:
        messages.append({"role": "user", "content": f"Text: {shot.text}"})
        messages.append({"role": "assistant", "content": _answer_json(shot.text, shot.spans)})
    messages.append({"role": "user", "content": f"Text: {query}"})
    return messages


def parse_response(raw: str) -> list[tuple[str, str]] | None:
    """Extract ``(label, text)`` pairs from a model answer; ``None`` if no valid JSON list."""
    lo, hi = raw.find("["), raw.rfind("]")
    if lo == -1 or hi <= lo:
        return None
    try:
        data = json.loads(raw[lo : hi + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    items = []
    for obj in data:
        if isinstance(obj, dict) and isinstance(obj.get("text"), str) and isinstance(
            obj.get("label"), str
        ):
            items.append((obj["label"].strip().lower(), obj["text"]))
    return items


class ExampleRetriever:
    """TF-IDF nearest-neighbour selection of in-context demonstrations."""

    def __init__(self, pool: Sequence[Example]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import linear_kernel

        self._pool = list(pool)
        self._vectorizer = TfidfVectorizer(sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform([ex.text for ex in self._pool])
        self._kernel = linear_kernel

    def top_k(self, query: str, k: int) -> list[Example]:
        sims = self._kernel(self._vectorizer.transform([query]), self._matrix).ravel()
        best = sims.argsort()[::-1][:k]
        return [self._pool[i] for i in reversed(best)]  # most similar last


def predict(cfg: Config, examples: Sequence[Example]) -> list[list[Span]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_seed(cfg.seed)
    labels = resolve_labels(cfg)
    system_prompt = build_system_prompt(labels, cfg.llm.label_definitions)
    retriever = ExampleRetriever(read_jsonl(cfg.data.train))

    tokenizer = AutoTokenizer.from_pretrained(cfg.llm.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.llm.model_name, torch_dtype="auto", device_map="auto"
    )
    model.eval()
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    predictions: list[list[Span]] = []
    parse_failures = unaligned = 0
    for ex in examples:
        messages = build_messages(system_prompt, retriever.top_k(ex.text, cfg.llm.k_shots), ex.text)
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=cfg.llm.max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )
        raw = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        items = parse_response(raw)
        if items is None:
            parse_failures += 1
            items = []
        aligned = align_spans(ex.text, items, set(labels))
        unaligned += aligned.unaligned
        predictions.append(aligned.spans)
    log.info(
        "LLM few-shot: %d documents, %d unparseable answers, %d unalignable spans",
        len(examples),
        parse_failures,
        unaligned,
    )
    return predictions
