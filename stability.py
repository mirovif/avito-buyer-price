"""Сравнение двух моделей на трёх непересекающихся частях очищенного train."""

import argparse
from hashlib import blake2b
from pathlib import Path

from models import CATEGORIES, predict, select
from prices import candidates
from run import calibrate, flatten, macro, paired_interval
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


def compare(path):
    merged = []
    results = {"linear": [], "boost": []}
    parts = folds(read_chats(path, "train"), read_chats(path, "val"))
    for i, (fit, dev, test) in enumerate(parts, 1):
        print(f"Fold {i} | fit={len(fit)} dev={len(dev)} test={len(test)}", flush=True)
        train = flatten(map(candidates, fit))
        dev_groups = list(map(candidates, dev))
        test_groups = list(map(candidates, test))
        items = flatten(dev_groups + test_groups)
        n = sum(map(len, dev_groups))
        merged.extend(test)
        for name, pooled in results.items():
            scores = select(name)(train, items)
            cutoff, _ = calibrate(dev, dev_groups, scores[:n], ("amount",))
            answers = predict(test_groups, scores[n:], cutoff, "amount")
            report(f"{name} cutoff={cutoff:.2f}", test, answers)
            pooled.extend(answers)

    for name, answers in results.items():
        report(f"Pooled OOF {name}", merged, answers)
    low, high = paired_interval(merged, results["boost"], results["linear"])
    print(f"Pooled OOF boost - linear | 95% CI [{low:+.5f}, {high:+.5f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    compare(parser.parse_args().data)
