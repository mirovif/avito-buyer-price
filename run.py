"""Запуск экспериментов и подготовка answer.csv из папки или ZIP-архива."""

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from models import CATEGORIES, predict, select, split_train
from prices import EXTRA, HIDDEN, candidates, excluded
from solution import clean_train, evaluate, read_chats, write_answer

METHODS = ("rules", "linear", "boost", "bert")
# Снимок настроек на dev. Для сравнения с predict отчёт проверяет совпадение.
DECODERS = {"boost": (0.30, "amount"), "blend": (0.40, "amount"), "refined": (0.40, "context")}


def decoder(method):
    if method not in DECODERS:
        raise ValueError(f"Нет настроек для {method}")
    return DECODERS[method]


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


def overlap(training, validation):
    """Поиск похожих текстов после очистки. Идентификаторы и роли не подменяем."""

    def key(chat, mask):
        turns = []
        for msg in chat.messages:
            text = msg.text.casefold()
            if mask:
                text = re.sub(r"\d+", "#", HIDDEN.sub("", text))
            turns.append((msg.seller, " ".join(text.split())))
        return tuple(turns)

    exact = {r.messages for r in training}
    normalized = {key(r, False) for r in training}
    templates = {key(r, True) for r in training}
    return (
        sum(r.messages in exact for r in validation),
        sum(key(r, False) in normalized for r in validation),
        [i for i, r in enumerate(validation) if key(r, True) in templates],
    )


def coverage(chats, groups):
    for vertical in CATEGORIES:
        positives = [
            (chat, g)
            for chat, g in zip(chats, groups, strict=True)
            if chat.vertical == vertical and chat.target != "NONE"
        ]
        hits = sum(any(c.text == chat.target for c in group) for chat, group in positives)
        kept = sum(
            any(c.text == chat.target and not excluded(c) for c in group) for chat, group in positives
        )
        print(f"{vertical:10} | точный фрагмент {hits}/{len(positives)} | после фильтра {kept}")


def repeated_targets(chats, groups):
    """Сколько разметок допускает несколько координат для одного текста цены."""
    repeated = ambiguous = 0
    for chat, group in zip(chats, groups, strict=True):
        hits = [c for c in group if c.text == chat.target]
        if len(hits) > 1:
            repeated += 1
            ambiguous += any(excluded(c) for c in hits)
    return repeated, ambiguous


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


def transitions(chats, before, after):
    """Число исправленных и испорченных ответов, включая NONE."""
    fixed = broken = 0
    for chat, old, new in zip(chats, before, after, strict=True):
        fixed += old != chat.target and new == chat.target
        broken += old == chat.target and new != chat.target
    return fixed, broken


def errors(chats, groups, answers):
    """По одной причине на ошибочный чат, в порядке этапов обработки."""
    counts = defaultdict(Counter)
    for chat, group, text in zip(chats, groups, answers, strict=True):
        if text == chat.target:
            continue
        matching = [c for c in group if c.text == chat.target]
        if chat.target == "NONE":
            kind = "extra"
        elif not matching:
            kind = "missing"
        elif all(excluded(c) for c in matching):
            kind = "filtered"
        elif text == "NONE":
            kind = "rejected"
        else:
            kind = "wrong"
        counts[chat.vertical][kind] += 1
    return counts


def ablations(chats, groups, scores, settings, answers):
    """Влияние каждого правила при неизменных оценках и пороге."""
    for label, flags in [("фильтр", {"filter_fees": False}), ("масштаб", {"infer_scale": False})]:
        before = predict(groups, scores, *settings, **flags)
        score = macro(evaluate(chats, before))
        fixed, broken = transitions(chats, before, answers)
        print(f"Без правила ({label}) {score:.5f} | с ним исправлено {fixed}, испорчено {broken}")


def report(name, dev, dev_groups, val, val_groups, scores, elapsed):
    n = sum(map(len, dev_groups))
    if name == "rules":
        cutoff, strategy = 0.5, "amount"
    else:
        cutoff, strategy = calibrate(dev, dev_groups, scores[:n])
        for variant in ["amount", "score"]:
            choice = calibrate(dev, dev_groups, scores[:n], (variant,))
            answers = predict(dev_groups, scores[:n], *choice)
            print(f"{name} | dev {variant} >= {choice[0]:.2f} | {macro(evaluate(dev, answers)):.5f}")
    if name in DECODERS and (cutoff, strategy) != decoder(name):
        print(
            f"На dev выбран {(cutoff, strategy)}. Для воспроизведения predict используем {decoder(name)}"
        )
        cutoff, strategy = decoder(name)
    answers = predict(val_groups, scores[n:], cutoff, strategy)
    stats = evaluate(val, answers)
    print(f"\n{name} | {elapsed:.1f} c | {strategy} >= {cutoff:.2f} | macro-F1 {macro(stats):.5f}")
    for key in CATEGORIES:
        s = stats[key]
        print(f"{key:10} | {s.f1:.5f} | C {s.correct:3}  P {s.predicted:3}  T {s.total:3}")
    if name in DECODERS:
        ablations(val, val_groups, scores[n:], (cutoff, strategy), answers)
        counts = errors(val, val_groups, answers)
        for key in CATEGORIES:
            print(f"{key:10} | ошибки {dict(counts[key])}")
    return answers


def compare_refined(dev, dev_groups, val, val_groups, scores, baseline):
    settings = decoder("refined")
    offset = sum(map(len, dev_groups))
    for label, chats, groups, values in [
        ("dev", dev, dev_groups, scores[:offset]),
        ("val", val, val_groups, scores[offset:]),
    ]:
        answers = predict(groups, values, *settings)
        stats = evaluate(chats, answers)
        print(f"refined | {label} | macro-F1 {macro(stats):.5f}")
        for key in CATEGORIES:
            s = stats[key]
            print(f"{key:10} | {s.f1:.5f} | C {s.correct:3}  P {s.predicted:3}  T {s.total:3}")
    fixed, broken = transitions(val, baseline, answers)
    low, high = paired_interval(val, answers, baseline)
    print(f"Относительно blend на val исправлено {fixed}, испорчено {broken}")
    print(f"Разница с blend, 95% интервал [{low:+.5f}, {high:+.5f}]")
    return answers


def compare(path, method):
    val = read_chats(path, "val")
    train, dev = split_train(clean_train(read_chats(path, "train"), val))
    print(f"Обучение {len(train)}, подбор порога {len(dev)}, оценка {len(val)}")
    exact, normalized, similar = overlap(train + dev, val)
    print(
        f"Совпадения val с train | точные {exact} | без регистра {normalized} | шаблоны {len(similar)}"
    )
    train_groups = list(map(candidates, train))
    x = flatten(train_groups)
    dev_groups = list(map(candidates, dev))
    val_groups = list(map(candidates, val))
    for label, chats, groups in [
        ("fit", train, train_groups),
        ("dev", dev, dev_groups),
        ("val", val, val_groups),
    ]:
        repeated, ambiguous = repeated_targets(chats, groups)
        print(f"{label} | повтор цели {repeated} | хотя бы один отсекается {ambiguous}")
    filter_losses(train + dev, train_groups + dev_groups)
    coverage(val, val_groups)
    y = flatten(dev_groups + val_groups)
    print(
        f"Кандидаты | обучение {len(x)} | dev {len(flatten(dev_groups))} | val {len(flatten(val_groups))}"
    )
    results, probabilities, times = {}, {}, {}
    methods = {"all": METHODS, "blend": ("boost", "bert"), "refined": ("boost", "bert")}.get(
        method, (method,)
    )
    for name in methods:
        start = perf_counter()
        scores = select(name)(x, y)
        elapsed = perf_counter() - start
        probabilities[name], times[name] = scores, elapsed
        results[name] = report(name, dev, dev_groups, val, val_groups, scores, elapsed)
        if "linear" in results and name not in ("rules", "linear"):
            low, high = paired_interval(val, results[name], results["linear"])
            print(f"Разница с linear, 95% интервал [{low:+.4f}, {high:+.4f}]")
    if method in ("all", "blend", "refined"):
        scores = blend(probabilities["boost"], probabilities["bert"])
        answers = report(
            "blend", dev, dev_groups, val, val_groups, scores, times["boost"] + times["bert"]
        )
        results["blend"] = answers
        low, high = paired_interval(val, answers, results["boost"])
        print(f"Разница с boost, 95% интервал [{low:+.4f}, {high:+.4f}]")
        if method in ("all", "refined"):
            results["refined"] = compare_refined(dev, dev_groups, val, val_groups, scores, answers)
    if method == "all":
        from tabular import score_boost

        start = perf_counter()
        averaged = score_boost(x, y, seeds=(42, 43, 44, 45, 46))
        elapsed = perf_counter() - start
        report("boost x5", dev, dev_groups, val, val_groups, averaged, elapsed)
        report(
            "blend x5",
            dev,
            dev_groups,
            val,
            val_groups,
            blend(averaged, probabilities["bert"]),
            elapsed + times["bert"],
        )
    if similar and len(similar) < len(val):
        keep = sorted(set(range(len(val))) - set(similar))
        for name, answers in results.items():
            stats = evaluate([val[i] for i in keep], [answers[i] for i in keep])
            print(f"{name} | без совпадающих шаблонов {len(keep)} | macro-F1 {macro(stats):.5f}")


def submit(path, method, output):
    inputs = [path / f"{split}.csv" for split in ("train", "val", "test")] if path.is_dir() else [path]
    if any(
        output.resolve() == source.resolve()
        or (source.exists() and output.exists() and output.samefile(source))
        for source in inputs
    ):
        raise ValueError("Файл ответа не должен заменять исходные данные")
    test = read_chats(path, "test")
    groups = list(map(candidates, test))
    y = flatten(groups)
    if not y:
        write_answer(output, test, ["NONE"] * len(test))
        return f"{output} | {len(test)} строк | 0 цен"
    train = clean_train(read_chats(path, "train") + read_chats(path, "val"), test)
    x = flatten(map(candidates, train))
    scores = select("boost")(x, y)
    if method in ("blend", "refined"):
        scores = blend(scores, select("bert")(x, y))
    answers = predict(groups, scores, *decoder(method))
    write_answer(output, test, answers)
    return (
        f"{output} | {len(train)} обучающих чатов | {len(answers)} строк | "
        f"{len(answers) - answers.count('NONE')} цен"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["evaluate", "predict"])
    parser.add_argument("data", type=Path, help="ZIP-архив или каталог с CSV")
    parser.add_argument("--model", default="refined", choices=(*METHODS, "all", "blend", "refined"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    if args.command == "evaluate":
        compare(args.data, args.model)
    else:
        if args.model not in DECODERS:
            parser.error("Для predict доступны boost, blend и refined")
        print(submit(args.data, args.model, args.output))


if __name__ == "__main__":
    # При перенаправлении в файл или CI Windows может выбрать cp1252.
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
