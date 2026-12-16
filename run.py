"""Запуск экспериментов и подготовка answer.csv из папки или ZIP-архива."""

import argparse
import re
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from models import CATEGORIES, predict, select, split_train
from prices import EXTRA, candidates, excluded
from solution import clean_train, evaluate, read_chats, write_answer

METHODS = ("rules", "linear", "boost", "bert")
THRESHOLDS = {"boost": 0.30, "blend": 0.40}


def blend(boost, bert):
    if len(boost) != len(bert):
        raise ValueError("Разное число оценок для ансамбля")
    return (np.asarray(boost) + np.asarray(bert)) / 2


def flatten(groups):
    return [c for group in groups for c in group]


def macro(stats):
    return mean(s.f1 for s in stats.values())


def calibrate(chats, groups, scores, strategies=("amount", "score")):
    """Общий для четырёх вертикалей порог. При равенстве предпочитаем максимум цены."""
    options = [(i / 100, strategy) for strategy in strategies for i in range(20, 71, 5)]

    def quality(option):
        answers = predict(groups, scores, *option)
        return macro(evaluate(chats, answers)), -abs(option[0] - 0.5)

    return max(options, key=quality)


def sampled_f1(gold, text, sample):
    total = (gold != "NONE")[sample].sum(axis=1)
    predicted = (text != "NONE")[sample].sum(axis=1)
    correct = ((text == gold) & (gold != "NONE"))[sample].sum(axis=1)
    return 2 * correct / np.maximum(1, predicted + total)


def paired_interval(chats, current, baseline, repeats=2000):
    """Процентильный интервал для разницы macro-F1 на одних и тех же чатах."""
    rng = np.random.default_rng(42)
    deltas = []
    for vertical in sorted({c.vertical for c in chats}):
        rows = [i for i, c in enumerate(chats) if c.vertical == vertical]
        sample = rng.integers(len(rows), size=(repeats, len(rows)), dtype=np.int32)
        gold = np.array([chats[i].target for i in rows])
        a = sampled_f1(gold, np.array(current)[rows], sample)
        b = sampled_f1(gold, np.array(baseline)[rows], sample)
        deltas.append(a - b)
    return np.quantile(np.mean(deltas, axis=0), [0.025, 0.975])


def coverage(chats, groups):
    for vertical in CATEGORIES:
        positives = [
            (chat, g)
            for chat, g in zip(chats, groups, strict=True)
            if chat.vertical == vertical and chat.target != "NONE"
        ]
        hits = sum(any(c.text == chat.target for c in group) for chat, group in positives)
        print(f"{vertical:10} | точная цена среди кандидатов {hits}/{len(positives)}")


def filter_losses(chats, groups):
    """Чаты, где фильтр уничтожил бы все вхождения верного ответа."""
    broad = re.compile(r"скидк|доставк|доплат", re.IGNORECASE)
    whole, close, narrow = 0, 0, 0
    for chat, group in zip(chats, groups, strict=True):
        correct = [c for c in group if c.text == chat.target]
        if correct:
            whole += all(broad.search(c.message) for c in correct)
            close += all(EXTRA.search(c.left) for c in correct)
            narrow += all(excluded(c) for c in correct)
    print(f"Потери на train | по сообщению {whole} | перед суммой {close} | точные обороты {narrow}")


def report(name, dev, dev_groups, val, val_groups, scores, elapsed):
    n = sum(map(len, dev_groups))
    if name == "rules":
        cutoff, strategy = 0.5, "amount"
    else:
        cutoff, strategy = calibrate(dev, dev_groups, scores[:n])
        for variant in ["amount", "score"]:
            choice = calibrate(dev, dev_groups, scores[:n], (variant,))
            answers = predict(dev_groups, scores[:n], *choice)
            print(f"{name} | dev {variant} ≥ {choice[0]:.2f} | {macro(evaluate(dev, answers)):.5f}")
    answers = predict(val_groups, scores[n:], cutoff, strategy)
    stats = evaluate(val, answers)
    print(f"\n{name} | {elapsed:.1f} c | {strategy} ≥ {cutoff:.2f} | macro-F1 {macro(stats):.5f}")
    for key in CATEGORIES:
        s = stats[key]
        print(f"{key:10} | {s.f1:.5f} | C {s.correct:3}  P {s.predicted:3}  T {s.total:3}")
    return answers


def compare(path, method):
    val = read_chats(path, "val")
    train, dev = split_train(clean_train(read_chats(path, "train"), val))
    print(f"Обучение {len(train)}, подбор порога {len(dev)}, оценка {len(val)}")
    train_groups = list(map(candidates, train))
    x = flatten(train_groups)
    dev_groups = list(map(candidates, dev))
    val_groups = list(map(candidates, val))
    filter_losses(train + dev, train_groups + dev_groups)
    coverage(val, val_groups)
    y = flatten(dev_groups + val_groups)
    results, probabilities, times = {}, {}, {}
    for name in METHODS if method == "all" else [method]:
        start = perf_counter()
        scores = select(name)(x, y)
        elapsed = perf_counter() - start
        probabilities[name], times[name] = scores, elapsed
        results[name] = report(name, dev, dev_groups, val, val_groups, scores, elapsed)
        if "linear" in results and name not in ("rules", "linear"):
            low, high = paired_interval(val, results[name], results["linear"])
            print(f"Δ к linear, 95% интервал [{low:+.4f}, {high:+.4f}]")
    if method == "all":
        scores = blend(probabilities["boost"], probabilities["bert"])
        answers = report(
            "blend", dev, dev_groups, val, val_groups, scores, times["boost"] + times["bert"]
        )
        low, high = paired_interval(val, answers, results["boost"])
        print(f"Δ к boost, 95% интервал [{low:+.4f}, {high:+.4f}]")


def submit(path, method, output):
    test = read_chats(path, "test")
    train = clean_train(read_chats(path, "train") + read_chats(path, "val"), test)
    x = flatten(map(candidates, train))
    groups = list(map(candidates, test))
    y = flatten(groups)
    scores = select("boost")(x, y)
    if method == "blend":
        scores = blend(scores, select("bert")(x, y))
    answers = predict(groups, scores, THRESHOLDS[method], "amount")
    write_answer(output, test, answers)
    print(
        f"{output} | {len(train)} обучающих чатов | {len(answers)} строк | "
        f"{len(answers) - answers.count('NONE')} цен"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["evaluate", "predict"])
    parser.add_argument("data", type=Path, help="ZIP-архив или каталог с CSV")
    parser.add_argument("--model", default="boost", choices=(*METHODS, "all", "blend"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    if args.command == "evaluate":
        if args.model == "blend":
            parser.error("Для оценки ансамбля укажите --model all")
        compare(args.data, args.model)
    else:
        if args.model not in THRESHOLDS:
            parser.error("Для predict доступны boost и blend")
        submit(args.data, args.model, args.output)


if __name__ == "__main__":
    main()
