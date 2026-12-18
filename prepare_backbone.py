"""Download pinned public encoder files; never sends local training data."""

import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", default="microsoft/mdeberta-v3-base")
parser.add_argument("--revision")
parser.add_argument("--output", type=Path, default=Path(".cache/mdeberta-backbone.json"))
args = parser.parse_args()
name = args.model
info = HfApi().model_info(name, revision=args.revision)
revision = info.sha
weights = "model.safetensors" if any(f.rfilename=="model.safetensors" for f in info.siblings) else "pytorch_model.bin"
path = snapshot_download(name, revision=revision, allow_patterns=[
    "config.json", "tokenizer*", "special_tokens_map.json", "spm.model",
    weights, "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt",
])
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps({
    "model": name, "revision": revision, "path": path,
}, indent=2), encoding="utf-8")
print(name, revision, path, flush=True)
