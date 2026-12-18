"""Build local baseline scores required by the validation experiments."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from models import split_train
from prices import candidates
from run import flatten
from solution import clean_train, read_chats
from experiments.stability import folds
from tabular import score_boost
from tinybert import score_bert


def prepare(data, outer=False):
    data = Path(data)
    if not data.is_file():
        raise ValueError("Expected the original data ZIP")
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    train, val = read_chats(data, "train"), read_chats(data, "val")
    fit, dev = split_train(clean_train(train, val))
    jobs = [(0, fit, dev, val)]
    if outer:
        jobs.extend((i, *parts) for i, parts in enumerate(folds(train, val), 1))
    folder = Path(".cache")
    folder.mkdir(exist_ok=True)
    for fold, fit, dev, holdout in jobs:
        items = flatten(map(candidates, dev + holdout))
        fit_items = flatten(map(candidates, fit))
        ids = np.asarray([c.chat_id for c in dev + holdout])
        fit_ids = np.asarray([c.chat_id for c in fit])
        paths = ([folder / "review-boost.npz", folder / "review-bert.npz"]
                 if fold == 0 else [folder / f"fold{fold}.npz"])
        if all(path.exists() for path in paths):
            for path in paths:
                with np.load(path) as cached:
                    if (cached["data_sha256"].item() != digest
                            or cached["ids"].tolist() != ids.tolist()
                            or cached["fit_ids"].tolist() != fit_ids.tolist()):
                        raise ValueError(f"Baseline cache mismatch: {path}")
            print(f"Baseline fold={fold}: verified cached scores", flush=True)
            continue
        print(f"Baseline fold={fold}: fit={len(fit)} dev={len(dev)} holdout={len(holdout)}", flush=True)
        boost = score_boost(fit_items, items)
        bert = score_bert(fit_items, items)
        if len(boost) != len(items) or len(bert) != len(items):
            raise ValueError("Baseline candidate count mismatch")
        meta = {"ids": ids, "fit_ids": fit_ids, "data_sha256": digest}
        if fold == 0:
            np.savez(paths[0], s=boost, **meta)
            np.savez(paths[1], s=bert, **meta)
        else:
            np.savez(paths[0], boost=boost, bert=bert, **meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--outer", action="store_true", help="Also prepare all three outer folds")
    args = parser.parse_args()
    prepare(args.data, args.outer)
