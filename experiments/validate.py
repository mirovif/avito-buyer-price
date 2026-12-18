"""Reproduce dev/val and optional outer validation for the selected recipe."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from experiments.baselines import prepare
from experiments.collect import run as collect
from experiments.context import run as validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--outer", action="store_true", help="Also train and pool all three outer folds")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    recipe = json.loads((Path(__file__).resolve().parents[1] / "configs/final-recipe.json").read_text(encoding="utf-8"))
    prepare(args.data, args.outer)
    for fold in ([0, 1, 2, 3] if args.outer else [0]):
        validate(SimpleNamespace(**recipe["config"], data=args.data, name="ruroberta-context",
                                 epochs=recipe["selected_epoch"], fold=fold,
                                 device=args.device, balanced=False))
    if args.outer:
        collect(SimpleNamespace(data=args.data, kind="context", name="ruroberta-context"))


if __name__ == "__main__":
    main()
