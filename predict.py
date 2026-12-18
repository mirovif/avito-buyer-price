"""Train the selected ensemble and export answer.csv from the task ZIP."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace


def run(args):
    data = args.data.resolve()
    output = args.output.resolve()
    if not data.is_file():
        raise ValueError("Expected the original ZIP with train.csv, val.csv and test.csv")
    if data == output:
        raise ValueError("Output must not replace the input ZIP")
    root = Path(__file__).resolve().parent
    os.environ.setdefault("HF_HOME", str(root / ".cache" / "huggingface"))
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    import torch
    if args.device == "cuda" and not (root / ".cache/final-ruroberta/context-test.npz").exists():
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; install CUDA PyTorch or pass --device cpu")
        if not torch.cuda.is_bf16_supported():
            raise ValueError("The selected GPU recipe requires BF16 support")

    from baseline import run as prepare_baseline
    from training import run as train_context

    previous = Path.cwd()
    try:
        os.chdir(root)
        prepare_baseline(SimpleNamespace(data=data))
        train_context(SimpleNamespace(data=data, output=output, device=args.device))
    finally:
        os.chdir(previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Original task ZIP")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--offline", action="store_true", help="Use previously downloaded pinned backbones")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
