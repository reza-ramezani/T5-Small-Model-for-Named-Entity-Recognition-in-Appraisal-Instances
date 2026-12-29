"""Predict Appraisal spans with this model (needs: pip install "appraisal-ner[train] @ git+https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances@598e3e390844e4bcf1835e705cba59c46086dfe2").

    python examples/predict_spans.py "I think this is a brilliant and very honest piece."

The model folder is taken from $APPRAISAL_MODEL_DIR, otherwise downloaded from the Hub (set REPO_ID below).
"""
import os
import sys
from pathlib import Path

from appraisal_ner.config import load_config
from appraisal_ner.data import Example
from appraisal_ner.models import bert as backend

REPO_ID = "<your-hub-username>/appraisal-bert-base-graduation"
root = Path(__file__).resolve().parents[1]
cfg = load_config(root / "appraisal_ner_config.yaml")
if os.environ.get("APPRAISAL_MODEL_DIR"):
    cfg.model.checkpoint = os.environ["APPRAISAL_MODEL_DIR"]
elif (root / "model.safetensors").exists():
    cfg.model.checkpoint = str(root)
else:
    from huggingface_hub import snapshot_download

    cfg.model.checkpoint = snapshot_download(REPO_ID)

texts = sys.argv[1:] or ["The editorial was a brilliant, deeply honest piece, but the mayor is a liar."]
examples = [Example(id=str(i), text=t, spans=[]) for i, t in enumerate(texts)]
for ex, spans in zip(examples, backend.predict(cfg, examples), strict=True):
    print(ex.text)
    for s in spans:
        print(f"  [{s.label}] {ex.text[s.start:s.end]!r} ({s.start}-{s.end})")
    if not spans:
        print("  (no spans)")
