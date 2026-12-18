"""Chat-level winner learning and noisy-label ablations on RuBERT-tiny2.

Experimental only. Checkpoints/scores are private in .cache; default CLI unchanged.
The NONE alternative has logit zero. Duplicate gold occurrences are marginalized.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from experiment_kaggle import metrics, summary
from models import predict, split_train
from prices import candidates
from run import flatten, paired_interval, transitions
from solution import clean_train, read_chats
from stability import folds
from tinybert import MODEL, REVISION, encode

DEVICE = "cpu"


def winner_loss(logits, groups):
    losses = []
    offset = 0
    for group in groups:
        z = logits[offset:offset+len(group)]
        offset += len(group)
        gold = torch.tensor([c.text == c.chat.target for c in group], device=z.device)
        denominator = torch.logsumexp(torch.cat([z, z.new_zeros(1)]), 0)
        numerator = torch.logsumexp(z[gold], 0) if gold.any() else z.new_zeros(())
        losses.append(denominator-numerator)
    return torch.stack(losses).mean()


def supervision(group, denoise):
    targets = np.array([c.text == c.chat.target for c in group], dtype=float)
    weights = np.ones(len(group))
    hits = [c for c, label in zip(group, targets) if label]
    if denoise and hits:
        last = max(c.index for c in hits)
        value = max(c.value for c in hits)
        for i, c in enumerate(group):
            if not targets[i] and c.index <= last and c.value < value:
                weights[i] = 0.
    return targets, weights


def score_model(train_groups, test_groups, objective, epochs=4, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    encoder = AutoModel.from_pretrained(MODEL, revision=REVISION,
                                       use_safetensors=MODEL == "cointegrated/rubert-tiny2")
    encoder.embeddings.requires_grad_(False)
    head = nn.Sequential(nn.Dropout(.15), nn.Linear(encoder.config.hidden_size, 1))
    encoder.to(DEVICE)
    head.to(DEVICE)
    train_groups = [g for g in train_groups if g and
                    (g[0].chat.target == "NONE" or any(c.text == c.chat.target for c in g))]
    train, test = flatten(train_groups), flatten(test_groups)
    training, scoring = encode(tokenizer, train), encode(tokenizer, test)
    offsets = np.cumsum([0]+[len(g) for g in train_groups])
    targets, weights = zip(*(supervision(g, objective == "denoise") for g in train_groups))
    targets = torch.tensor(np.concatenate(targets), dtype=torch.float, device=DEVICE)
    weights = torch.tensor(np.concatenate(weights), dtype=torch.float, device=DEVICE)
    optimizer = torch.optim.AdamW([
        {"params": encoder.encoder.parameters(), "lr": 6e-5 if "tiny" in MODEL else 2e-5},
        {"params": head.parameters(), "lr": 7e-4}])
    # Group minibatches: every chat stays whole, irrespective of label/value.
    order = np.argsort([max(len(training[j][0]) for j in range(offsets[i],offsets[i+1]))
                       for i in range(len(train_groups))], kind="stable")
    packs, pack, count = [], [], 0
    for i in order:
        if pack and (count+len(train_groups[i]) > 64 or len(pack) >= 48):
            packs.append(pack)
            pack, count = [], 0
        pack.append(i)
        count += len(train_groups[i])
    if pack:
        packs.append(pack)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1., end_factor=.1,
                                                   total_iters=epochs*len(packs))

    def logits(indices, data):
        rows = [torch.tensor(data[i][0]) for i in indices]
        ids = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0).to(DEVICE)
        positions = [data[i][1] for i in indices]
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=DEVICE == "cuda" and torch.cuda.is_bf16_supported()):
            hidden = encoder(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state
            output = head(hidden[torch.arange(len(ids),device=DEVICE),positions]).flatten()
        return output.float()

    elapsed = perf_counter()
    for epoch in range(epochs):
        encoder.train()
        head.train()
        np.random.shuffle(packs)
        losses = []
        for step, pack in enumerate(packs, 1):
            indices = [j for i in pack for j in range(offsets[i],offsets[i+1])]
            optimizer.zero_grad(set_to_none=True)
            z = logits(indices, training)
            if objective == "winner":
                loss = winner_loss(z, [train_groups[i] for i in pack])
            else:
                w = weights[indices]
                raw = nn.functional.binary_cross_entropy_with_logits(z, targets[indices], reduction="none")
                loss = (raw*w).sum()/w.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters())+list(head.parameters()),1.)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            if "tiny" not in MODEL and step % 50 == 0:
                print(f"{MODEL} epoch={epoch+1} step={step}/{len(packs)} elapsed={perf_counter()-elapsed:.1f}s", flush=True)
        print(f"{objective} epoch={epoch+1}/{epochs} loss={np.mean(losses):.5f} elapsed={perf_counter()-elapsed:.1f}s", flush=True)
    encoder.eval()
    head.eval()
    result = np.zeros(len(test))
    order = np.argsort([len(row) for row,_ in scoring], kind="stable")
    with torch.inference_mode():
        for start in range(0,len(order),64):
            ids = order[start:start+64]
            result[ids] = logits(ids,scoring).sigmoid().cpu().numpy()
    return result


def select_settings(chats, groups, scores):
    options = [(threshold, mode) for mode in ("score", "context", "amount")
               for threshold in (.25,.35,.4,.5,.6)]
    return max(options, key=lambda x: (metrics(chats,predict(groups,scores,*x))["macro"],
                                      -abs(x[0]-.4)))


def run(args):
    train, val = read_chats(args.data,"train"), read_chats(args.data,"val")
    if args.fold:
        fit, dev, test = list(folds(train,val))[args.fold-1]
        cache = np.load(f".cache/fold{args.fold}.npz")
        boost, bert = cache["boost"],cache["bert"]
    else:
        fit, dev = split_train(clean_train(train,val))
        test = val
        boost = np.load(".cache/review-boost.npz")["s"]
        bert = np.load(".cache/review-bert.npz")["s"]
    fg,dg,tg = [list(map(candidates,rows)) for rows in (fit,dev,test)]
    n = sum(map(len,dg))
    assert len(boost) == sum(map(len,dg+tg))
    key = f"{args.objective}-fold{args.fold}-epochs{args.epochs}"
    if args.backbone != "tiny":
        key += "-"+args.backbone
    if DEVICE != "cpu":
        key += "-"+DEVICE
    output = Path(".cache")/f"kaggle-neural-{key}.npz"
    if output.exists():
        cache = np.load(output)
        scores = cache["scores"]
        assert cache["ids"].tolist() == [c.chat_id for c in dev+test]
    else:
        if args.objective == "span":
            from experiment_span import score_span
            scores = score_span(fg,dg+tg,args.epochs,device=DEVICE,
                                model_name=MODEL, revision=REVISION)
        else:
            scores = score_model(fg,dg+tg,args.objective,args.epochs)
        np.savez(output,scores=scores,ids=[c.chat_id for c in dev+test])
    baseline = predict(tg,(boost[n:]+bert[n:])/2,.4,"context")
    result = {"baseline": summary("BASELINE",test,baseline),"variants":{}}
    for name,p in {"neural":scores,"boost_neural":(boost+scores)/2,
                   "three_way":(boost+bert+scores)/3}.items():
        settings = select_settings(dev,dg,p[:n])
        answers = predict(tg,p[n:],*settings)
        record = summary(f"{name} inner-selected={settings}",test,answers)
        record["settings"] = settings
        record["dev"] = metrics(dev,predict(dg,p[:n],*settings))
        record["fixed_broken"] = transitions(test,baseline,answers)
        record["delta_ci95"] = paired_interval(test,answers,baseline).tolist()
        result["variants"][name] = record
        # Fixed production decoder is also evaluated, pre-specified separately.
        answers = predict(tg,p[n:],.4,"context")
        result["variants"][name+"_fixed"] = summary(name+" FIXED",test,answers)
    Path(".cache",f"kaggle-neural-{key}.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--objective",choices=["winner","denoise","span","bce"],default="winner")
    parser.add_argument("--backbone",choices=["tiny","base"],default="tiny")
    parser.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    parser.add_argument("--epochs",type=int,default=4)
    parser.add_argument("--fold",type=int,choices=[0,1,2,3],default=0)
    args = parser.parse_args()
    DEVICE = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if DEVICE == "auto":
        DEVICE = "cpu"
    if DEVICE == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable: install CUDA-enabled PyTorch on the GPU computer")
    if args.backbone == "base":
        MODEL = "DeepPavlov/rubert-base-cased"
        REVISION = "4036cab694767a299f2b9e6492909664d9414229"
    run(args)
