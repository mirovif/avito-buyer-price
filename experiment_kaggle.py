"""Reproducible Kaggle-inspired experiments; never changes production predictions.

Cached experiments fit the second stage on INNER dev only and evaluate on the
outer test. Training on the other outer folds' predictions would leak indirectly.
Only aggregate metrics are written; conversations remain private.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction import DictVectorizer

from intent import contextual_score
from models import CATEGORIES, predict, split_train
from prices import candidates, excluded
from rank_offers import rank_scores
from run import flatten, macro, paired_interval, transitions
from solution import clean_train, evaluate, read_chats
from span_refine import refine_span
from stability import folds
from tabular import negotiation, traits


def metrics(chats, answers):
    stats = evaluate(chats, answers)
    return {"macro": macro(stats), **{k: stats[k].f1 for k in CATEGORIES}}


def summary(label, chats, answers):
    result = metrics(chats, answers)
    print(label + " | " + " ".join(f"{k}={v:.5f}" for k, v in result.items()), flush=True)
    return result


def refined_text(c):
    return refine_span(c.chat, [c], [1.0], c.text)


def audit(chats):
    groups = list(map(candidates, chats))
    result = {}
    for vertical in CATEGORIES:
        rows = [(c, g) for c, g in zip(chats, groups) if c.vertical == vertical]
        positive = [(c, g) for c, g in rows if c.target != "NONE"]
        total = len(positive)
        raw = sum(any(x.text == c.target for x in g) for c, g in positive)
        refined = sum(any(refined_text(x) == c.target for x in g) for c, g in positive)
        recoverable = sum(any(c.target in m.text for m in c.messages if not m.seller)
                          for c, _ in positive)
        result[vertical] = {"chats": len(rows), "positive": total,
                            "raw_hits": raw, "refined_hits": refined,
                            "buyer_substring": recoverable,
                            "oracle_raw_f1": 2 * raw / max(1, raw + total),
                            "oracle_refined_f1": 2 * refined / max(1, refined + total),
                            "multiple_candidates": sum(len(g) > 1 for _, g in rows)}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def features(groups, boost, bert):
    rows, labels, sizes = [], [], []
    offset = 0
    for group in groups:
        if not group:
            continue
        n = len(group)
        b, t = np.asarray(boost[offset:offset+n]), np.asarray(bert[offset:offset+n])
        offset += n
        p = (b + t) / 2
        ranked = rank_scores(group[0].chat, group, p, .4)
        adjusted = [contextual_score(c, x, .4) for c, x in zip(group, ranked)]
        values = np.array([c.value for c in group])
        common = {"count": n, "max_boost": float(max(b)), "max_bert": float(max(t)),
                  "max_blend": float(max(p)), "max_adjusted": float(max(adjusted)),
                  "category": group[0].chat.vertical}
        for i, c in enumerate(group):
            other = np.delete(p, i)
            row = traits(c) | negotiation(c) | common | {
                "null": False, "boost": b[i], "bert": t[i], "blend": p[i],
                "disagreement": abs(b[i]-t[i]), "ranked": ranked[i],
                "adjusted": adjusted[i], "excluded": excluded(c),
                "competitor": float(max(other, default=0)),
                "margin": float(p[i]-max(other, default=0)),
                "higher_confident": int(sum((values > c.value) & (p >= .4))),
                "lower_confident": int(sum((values < c.value) & (p >= .4))),
                "value_rank": float(sum(values <= c.value)/n),
                "candidate_order": i/max(1,n-1),
                "same_text": sum(x.text == c.text for x in group),
            }
            rows.append(row)
            labels.append(c.text == c.chat.target or refined_text(c) == c.chat.target)
        rows.append(common | {"null": True, "boost": 0., "bert": 0., "blend": 0.})
        labels.append(group[0].chat.target == "NONE")
        sizes.append(n+1)
    if offset != len(boost) or len(boost) != len(bert):
        raise ValueError("Candidate cache mismatch")
    return rows, np.asarray(labels, dtype=int), sizes


def decode_meta(groups, scores, mode="direct", threshold=.4):
    answers, offset = [], 0
    for group in groups:
        if not group:
            answers.append("NONE")
            continue
        logits = np.asarray(scores[offset:offset+len(group)+1])
        offset += len(group)+1
        if mode == "direct":
            i = int(np.argmax(logits))
            answers.append("NONE" if i == len(group) else refined_text(group[i]))
        else:
            # Compare each span with the explicit NONE alternative.
            probs = 1/(1+np.exp(-np.clip(logits[:-1]-logits[-1], -30, 30)))
            answers.extend(predict([group], probs, threshold, "context"))
    if offset != len(scores):
        raise ValueError("Meta output mismatch")
    return answers


def meta_predict(training, scoring, objective, rounds=120):
    rows, labels, sizes = training
    val_rows, _, val_sizes = scoring
    vectorizer = DictVectorizer(dtype=np.float32)
    x = vectorizer.fit_transform(rows)
    y = vectorizer.transform(val_rows)
    params = {"objective": objective, "learning_rate": .035, "num_leaves": 7,
              "min_data_in_leaf": 35, "lambda_l2": 10., "verbosity": -1,
              "num_threads": 6, "deterministic": True, "force_col_wise": True,
              "seed": 42}
    data = lgb.Dataset(x, label=labels, group=sizes if objective == "lambdarank" else None)
    if objective == "lambdarank":
        params.update(lambdarank_truncation_level=3, label_gain=[0, 1])
    model = lgb.train(params, data, num_boost_round=rounds)
    return model.predict(y, raw_score=True), model.predict(x, raw_score=True)


def cached(path, output):
    train, val = read_chats(path, "train"), read_chats(path, "val")
    records, merged, pooled_base, pooled = [], [], [], {}
    for i, (_, dev, test) in enumerate(folds(train, val), 1):
        print(f"OUTER FOLD {i}; fit meta on dev={len(dev)}, test={len(test)}", flush=True)
        dg, tg = list(map(candidates, dev)), list(map(candidates, test))
        n = sum(map(len, dg))
        cache = np.load(f".cache/fold{i}.npz")
        assert len(cache["boost"]) == n+sum(map(len,tg))
        a = features(dg, cache["boost"][:n], cache["bert"][:n])
        b = features(tg, cache["boost"][n:], cache["bert"][n:])
        base = predict(tg, (cache["boost"][n:]+cache["bert"][n:])/2, .4, "context")
        record = {"fold": i, "baseline": summary("refined", test, base), "variants": {}}
        merged.extend(test)
        pooled_base.extend(base)
        for objective in ("binary", "lambdarank"):
            scores, inner = meta_predict(a, b, objective)
            for mode in ("direct", "context"):
                name = objective+"_"+mode
                answers = decode_meta(tg, scores, mode)
                pooled.setdefault(name, []).extend(answers)
                record["variants"][name] = summary(name, test, answers)
        records.append(record)
    result = {"folds": records, "baseline": summary("OOF refined", merged, pooled_base),
              "variants": {}}
    for name, answers in pooled.items():
        result["variants"][name] = summary("OOF "+name, merged, answers)
        result["variants"][name]["fixed_broken"] = transitions(merged, pooled_base, answers)
        result["variants"][name]["delta_ci95"] = paired_interval(merged, answers, pooled_base).tolist()
    # Same experiment on original dev -> val; val never fits the second stage.
    _, dev = split_train(clean_train(train, val))
    dg, vg = list(map(candidates, dev)), list(map(candidates, val))
    n = sum(map(len, dg))
    boost = np.load(".cache/review-boost.npz")["s"]
    bert = np.load(".cache/review-bert.npz")["s"]
    a = features(dg, boost[:n], bert[:n])
    b = features(vg, boost[n:], bert[n:])
    result["val"] = {"baseline": summary("VAL refined", val, predict(vg, (boost[n:]+bert[n:])/2, .4, "context"))}
    for objective in ("binary", "lambdarank"):
        scores, _ = meta_predict(a, b, objective)
        for mode in ("direct", "context"):
            result["val"][objective+"_"+mode] = summary("VAL "+objective+"_"+mode, val, decode_meta(vg, scores, mode))
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "cached"])
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".cache/kaggle-experiments.json"))
    args = parser.parse_args()
    if args.command == "audit":
        result = {s: audit(read_chats(args.data, s)) for s in ("train", "val")}
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        cached(args.data, args.output)
