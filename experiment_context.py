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

from experiment_kaggle import metrics, summary
from models import CATEGORIES, predict, split_train
from prices import HIDDEN, candidates
from run import flatten, paired_interval, transitions
from solution import clean_train, read_chats
from stability import folds

BASE_MODEL = "DeepPavlov/rubert-base-cased"
BASE_REVISION = "4036cab694767a299f2b9e6492909664d9414229"
WEIGHTS = (0., .1, .2, .35, .5, .75, 1.)
THRESHOLDS = (.25, .35, .4, .5, .6)


def encode_candidates(tokenizer, groups, max_length=256):
    """Keep the indicated buyer mention even at the end of a long dialogue."""
    rows = []
    for group in groups:
        if not group:
            continue
        chat = group[0].chat
        text, offsets = "", []
        for message in chat.messages:
            text += "продавец: " if message.seller else "покупатель: "
            offsets.append(len(text))
            # Preserve character offsets while removing anonymization markup.
            text += HIDDEN.sub(lambda m: " " * len(m[0]), message.text).replace("[MASK]", "      ") + "\n"
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, spans = encoded["input_ids"], encoded["offset_mapping"]
        prefix = tokenizer.encode(CATEGORIES[chat.vertical] + ". Цена покупателя.", add_special_tokens=False)
        budget = max_length - len(prefix) - 5
        if budget < 8:
            raise ValueError("Context limit is too small")
        for candidate in group:
            start = offsets[candidate.index] + candidate.start
            end = offsets[candidate.index] + candidate.end
            hits = [i for i, (a, b) in enumerate(spans) if b > a and a < end and b > start]
            if not hits or hits[-1] - hits[0] + 1 > budget:
                raise ValueError("Candidate does not fit its context window")
            first, last = hits[0], hits[-1]
            lo = max(0, min(first - budget // 2, len(ids) - budget))
            lo = max(lo, last - budget + 1)
            hi = min(len(ids), lo + budget)
            before = [tokenizer.cls_token_id] + prefix + [tokenizer.sep_token_id] + ids[lo:first]
            marker = len(before)
            row = before + [tokenizer.mask_token_id] + ids[first:last+1]
            bounds = (marker + 1, len(row))
            row += [tokenizer.sep_token_id] + ids[last+1:hi] + [tokenizer.sep_token_id]
            assert len(row) <= max_length
            rows.append((row, marker, bounds))
    return rows


class ContextModel(nn.Module):
    def __init__(self, encoder, pooling="last4"):
        super().__init__()
        self.encoder = encoder
        self.pooling = pooling
        hidden = encoder.config.hidden_size
        self.projection = nn.Sequential(nn.Linear(hidden * 4, hidden // 2), nn.GELU(), nn.LayerNorm(hidden // 2))
        self.output = nn.Linear(hidden // 2, 1)
        self.dropouts = nn.ModuleList(nn.Dropout(p) for p in (.1, .2, .3, .4, .5))

    def forward(self, ids, mask, markers, bounds):
        output = self.encoder(input_ids=ids, attention_mask=mask,
                              output_hidden_states=self.pooling == "last4")
        hidden = (torch.stack(output.hidden_states[-4:]).mean(0)
                  if self.pooling == "last4" else output.last_hidden_state)
        index = torch.arange(len(ids), device=ids.device)
        positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
        member = (positions >= bounds[:, :1]) & (positions < bounds[:, 1:])
        mean = (hidden * member[:, :, None]).sum(1) / member.sum(1, keepdim=True).clamp_min(1)
        maximum = hidden.masked_fill(~member[:, :, None], torch.finfo(hidden.dtype).min).amax(1)
        features = self.projection(torch.cat([hidden[:, 0], hidden[index, markers], mean, maximum], -1))
        if self.training:
            return torch.stack([self.output(drop(features)) for drop in self.dropouts]).mean(0).flatten().float()
        return self.output(features).flatten().float()


def batch_tensors(rows, indices, device, pad_id):
    ids = nn.utils.rnn.pad_sequence([torch.tensor(rows[i][0]) for i in indices],
                                    batch_first=True, padding_value=pad_id).to(device)
    markers = torch.tensor([rows[i][1] for i in indices], device=device)
    bounds = torch.tensor([rows[i][2] for i in indices], device=device)
    return ids, ids.ne(pad_id), markers, bounds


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


def parameter_groups(model, lr):
    groups = {}
    depth = model.encoder.config.num_hidden_layers
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        rate = lr * 5 if not name.startswith("encoder.") else lr * .9**(depth+1)
        if name.startswith("encoder.") and ".layer." in name:
            layer = int(name.split(".layer.")[1].split(".")[0])
            rate = lr * .9**(depth-1-layer)
        decay = 0. if name.endswith("bias") or "LayerNorm" in name or "layer_norm" in name else .01
        groups.setdefault((rate, decay), []).append(parameter)
    return [{"params": parameters, "lr": rate, "weight_decay": decay}
            for (rate, decay), parameters in groups.items()]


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


def infer(model, tokenizer, rows, args):
    model.eval()
    scores = np.zeros(len(rows))
    order = np.argsort([len(row[0]) for row in rows], kind="stable")
    with torch.inference_mode():
        for begin in range(0, len(order), args.batch*2):
            indices = order[begin:begin+args.batch*2]
            batch = batch_tensors(rows, indices, args.device, tokenizer.pad_token_id)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                scores[indices] = model(*batch).sigmoid().cpu().numpy()
    return scores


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
