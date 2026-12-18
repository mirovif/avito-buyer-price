"""Candidate-centred dialogue encoders inspired by Kaggle extraction solutions.

Every epoch is selected on dev only. Val is scored after checkpoint selection.
Private checkpoints contain weights only; reports contain aggregate metrics.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from experiments.metrics import metrics, summary
from context_model import ContextModel, batch_tensors, encode_candidates, parameter_groups, infer
from models import CATEGORIES, predict, split_train
from prices import candidates
from run import flatten, paired_interval, transitions
from solution import clean_train, read_chats
from experiments.stability import folds

BASE_MODEL = "DeepPavlov/rubert-base-cased"
BASE_REVISION = "4036cab694767a299f2b9e6492909664d9414229"
WEIGHTS = (0., .1, .2, .35, .5, .75, 1.)
THRESHOLDS = (.25, .35, .4, .5, .6)


def settings(chats, groups, scores, baseline):
    best = None
    for weight in WEIGHTS:
        blend = (1-weight)*baseline + weight*scores
        for threshold in THRESHOLDS:
            score = metrics(chats, predict(groups, blend, threshold, "context"))["macro"]
            key = (score, -weight, -abs(threshold-.4))
            if best is None or key > best[0]:
                best = (key, weight, threshold)
    return {"dev_macro": best[0][0], "weight": best[1], "threshold": best[2]}


def train_model(args, fit, dev, fg, dg, baseline, folder):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    encoder = AutoModel.from_pretrained(args.model, revision=args.revision)
    model = ContextModel(encoder, args.pooling).to(args.device)
    training = encode_candidates(tokenizer, fg, args.length)
    validation = encode_candidates(tokenizer, dg, args.length)
    items = flatten(fg)
    targets = torch.tensor([c.text == c.chat.target for c in items], dtype=torch.float, device=args.device)
    counts = {category: sum(c.chat.vertical == category for c in items) for category in CATEGORIES}
    weights = torch.tensor([min(4., (max(counts.values()) / counts[c.chat.vertical])**.5)
                            if args.balanced else 1. for c in items], device=args.device)
    offsets = np.cumsum([0]+[len(g) for g in fg])
    order = np.argsort([len(row[0]) for row in training], kind="stable")
    packs = [order[i:i+args.batch] for i in range(0, len(order), args.batch)]
    optimizer = torch.optim.AdamW(parameter_groups(model, args.lr))
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(.1*len(packs)*args.epochs)),
                                               len(packs)*args.epochs)
    best = (-1., -1.)
    elapsed = perf_counter()
    history = []
    for epoch in range(1, args.epochs+1):
        model.train()
        np.random.shuffle(packs)
        losses = []
        for step, indices in enumerate(packs, 1):
            optimizer.zero_grad(set_to_none=True)
            batch = batch_tensors(training, indices, args.device, tokenizer.pad_token_id)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                logits = model(*batch)
            raw = nn.functional.binary_cross_entropy_with_logits(logits, targets[indices], reduction="none")
            loss = (raw*weights[indices]).sum()/weights[indices].sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            if step % 150 == 0:
                print(f"epoch={epoch} step={step}/{len(packs)} loss={np.mean(losses):.5f} elapsed={perf_counter()-elapsed:.1f}s", flush=True)
        scores = infer(model, tokenizer, validation, args)
        selected = settings(dev, dg, scores, baseline)
        standalone = max(metrics(dev, predict(dg, scores, t, "context"))["macro"] for t in THRESHOLDS)
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "elapsed": perf_counter()-elapsed,
                  "standalone_dev": standalone, **selected}
        history.append(record)
        print(json.dumps(record), flush=True)
        (folder/"history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        key = (selected["dev_macro"], standalone)
        if key > best:
            best = key
            torch.save({"model": model.state_dict(), "epoch": epoch, "selection": selected,
                        "standalone_dev": standalone}, folder/"best.pt")
            np.save(folder/"dev-scores.npy", scores)
    return model, tokenizer


def run(args):
    train, val = read_chats(args.data, "train"), read_chats(args.data, "val")
    if args.fold:
        fit, dev, test = list(folds(train, val))[args.fold-1]
        cache = np.load(f".cache/fold{args.fold}.npz")
        baseline = (cache["boost"]+cache["bert"])/2
    else:
        fit, dev = split_train(clean_train(train, val))
        test = val
        baseline = (np.load(".cache/review-boost.npz")["s"]+np.load(".cache/review-bert.npz")["s"])/2
    fg, dg, tg = [list(map(candidates, rows)) for rows in (fit, dev, test)]
    n = sum(map(len, dg))
    assert len(baseline) == sum(map(len, dg+tg))
    folder = Path(".cache/context")/args.name/f"fold{args.fold}-seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {"data": str(args.data), "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    config_path = folder/"config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Run name already exists with different code or configuration")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    if (folder/"report.json").exists():
        print((folder/"report.json").read_text(encoding="utf-8"))
        return
    model, tokenizer = train_model(args, fit, dev, fg, dg, baseline[:n], folder)
    checkpoint = torch.load(folder/"best.pt", map_location=args.device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    del checkpoint["model"]
    dev_scores = np.load(folder/"dev-scores.npy")
    scores = np.concatenate([dev_scores, infer(model, tokenizer, encode_candidates(tokenizer, tg, args.length), args)])
    np.savez(folder/"scores.npz", scores=scores, ids=[c.chat_id for c in dev+test])
    base_answers = predict(tg, baseline[n:], .4, "context")
    selected = checkpoint["selection"]
    mixed = (1-selected["weight"])*baseline[n:] + selected["weight"]*scores[n:]
    answers = predict(tg, mixed, selected["threshold"], "context")
    threshold = max(THRESHOLDS, key=lambda t: (metrics(dev, predict(dg, dev_scores, t, "context"))["macro"], -abs(t-.4)))
    result = {"config": config, "selected_epoch": checkpoint["epoch"], "selection": selected,
              "baseline": summary("BASELINE", test, base_answers),
              "blend": summary("DEV-SELECTED BLEND", test, answers),
              "standalone": summary(f"STANDALONE threshold={threshold}", test, predict(tg, scores[n:], threshold, "context")),
              "standalone_dev": checkpoint["standalone_dev"], "fixed_broken": transitions(test, base_answers, answers),
              "delta_ci95": paired_interval(test, answers, base_answers).tolist()}
    (folder/"report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "config"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--pooling", choices=["last", "last4"], default="last4")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, choices=[0,1,2,3], default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--balanced", action="store_true")
    run(parser.parse_args())
