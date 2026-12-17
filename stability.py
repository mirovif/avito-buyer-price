"""Сравнение моделей на трёх непересекающихся частях очищенного train."""

import argparse
from hashlib import blake2b
from pathlib import Path

from models import CATEGORIES, predict, select
from prices import candidates
from run import blend, calibrate, decoder, flatten, macro, paired_interval
from solution import clean_train, evaluate, read_chats


def bucket(chat, seed, count):
    key = f"{seed}:{chat.chat_id}".encode()
    return int.from_bytes(blake2b(key, digest_size=8).digest(), "big") % count


def folds(train, val):
    chats = clean_train(train, val)
    ids = {c.chat_id for c in chats}
    if len(ids) != len(chats):
        raise ValueError("Повторный chat_id после очистки train")
    seen = []
    for i in range(3):
        fit, dev, test = [], [], []
        for chat in chats:
            if bucket(chat, "outer", 3) == i:
                test.append(chat)
            elif bucket(chat, i, 5) == 0:
                dev.append(chat)
            else:
                fit.append(chat)
        seen.extend(c.chat_id for c in test)
        yield fit, dev, test
    if len(seen) != len(ids) or set(seen) != ids:
        raise ValueError("Каждый chat_id должен оцениваться ровно один раз")


def report(label, chats, answers):
    stats = evaluate(chats, answers)
    detail = " ".join(f"{key}={stats[key].f1:.5f}" for key in CATEGORIES)
    print(f"{label} | macro-F1={macro(stats):.5f} | {detail}", flush=True)


def fold_scores(train, items, with_bert):
    scores = {name: select(name)(train, items) for name in ("linear", "boost")}
    scores["light"] = blend(scores["boost"], scores["linear"])
    if with_bert:
        scores["bert"] = select("bert")(train, items)
        scores["blend"] = blend(scores["boost"], scores["bert"])
    return scores


def fixed_predictions(name, groups, scores):
    return predict(groups, scores, *decoder(name))


def compare(path, with_bert=False):
    merged = []
    results = {"linear": [], "boost": []}
    fixed = {"boost": [], "blend": [], "refined": []} if with_bert else {}
    parts = folds(read_chats(path, "train"), read_chats(path, "val"))
    for i, (fit, dev, test) in enumerate(parts, 1):
        print(f"Fold {i} | fit={len(fit)} dev={len(dev)} test={len(test)}", flush=True)
        train = flatten(map(candidates, fit))
        dev_groups = list(map(candidates, dev))
        test_groups = list(map(candidates, test))
        items = flatten(dev_groups + test_groups)
        n = sum(map(len, dev_groups))
        merged.extend(test)
        for name, scores in fold_scores(train, items, with_bert).items():
            cutoff, _ = calibrate(dev, dev_groups, scores[:n], ("amount",))
            answers = predict(test_groups, scores[n:], cutoff, "amount")
            report(f"{name} cutoff={cutoff:.2f}", test, answers)
            results.setdefault(name, []).extend(answers)
            if name in fixed:
                answers = fixed_predictions(name, test_groups, scores[n:])
                report(f"Fixed {name} cutoff={decoder(name)[0]:.2f}", test, answers)
                fixed[name].extend(answers)
            if name == "blend":
                answers = fixed_predictions("refined", test_groups, scores[n:])
                report("Fixed refined cutoff=0.40", test, answers)
                fixed["refined"].extend(answers)

    for name, answers in results.items():
        report(f"Pooled OOF {name}", merged, answers)
    low, high = paired_interval(merged, results["boost"], results["linear"])
    print(f"Pooled OOF boost - linear | 95% CI [{low:+.5f}, {high:+.5f}]")
    low, high = paired_interval(merged, results["light"], results["boost"])
    print(f"Pooled OOF light - boost | 95% CI [{low:+.5f}, {high:+.5f}]")
    if with_bert:
        low, high = paired_interval(merged, results["blend"], results["boost"])
        print(f"Pooled OOF blend - boost | 95% CI [{low:+.5f}, {high:+.5f}]")
        for name, answers in fixed.items():
            report(f"Fixed OOF {name}", merged, answers)
        low, high = paired_interval(merged, fixed["blend"], fixed["boost"])
        print(f"Fixed OOF blend - boost | 95% CI [{low:+.5f}, {high:+.5f}]")
        low, high = paired_interval(merged, fixed["refined"], fixed["blend"])
        print(f"Fixed OOF refined - blend | 95% CI [{low:+.5f}, {high:+.5f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--with-bert", action="store_true", help="Добавить RuBERT и ансамбль")
    args = parser.parse_args()
    compare(args.data, args.with_bert)
