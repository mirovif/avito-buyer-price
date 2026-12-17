"""Восстановление границ суммы без изменения её написания и оценок моделей."""

import re
from dataclasses import replace

from prices import SUFFIX, excluded

PREFIX = re.compile(r"\bтыс(?:яч[аи]?)?\.? +(?:за +)?$", re.IGNORECASE)
ABBREVIATION = re.compile(r"(?:млн|мил|тыс|т|м)\. +(?:руб|р)$", re.IGNORECASE)
# Необычные разделители разрядов. У двоеточия исключаем время («до 18:30»).
PARTS = re.compile(
    rf"\b(?:\d+['’]\d{{1,3}}|\d+ *[.:] *000|\d +млн +\d{{3}}\.000)"
    rf"(?!\d)(?: *(?:\. *)?{SUFFIX})?",
    re.IGNORECASE,
)
UNIT = re.compile(
    rf"(?: *[.,] *(?!к\b|т\. *к\b){SUFFIX}| *(?:тысч|тсч|тч|т[иы][шч]|тис|ти[сщ][яи]ч[иа]?|"
    r"тысяче|милион(?:а|ов)?|лимон(?:а|ов)?|рэ|дирхам(?:а|ов)?)\b)",
    re.IGNORECASE,
)
RATE = re.compile(r"(?:/ *(?:мес(?:яц)?|сутки|час|м2|м²|кг|км)|\+ *(?:ку|коммуналка))\b", re.IGNORECASE)


def _bounds(c):
    """Поиск границ суммы в исходной реплике перед повторной проверкой контекста."""
    if c.upper or not c.text[0].isdigit():
        return None
    if re.fullmatch(r"\d{1,2}", c.text) and (prefix := PREFIX.search(c.left)):
        before = c.left[: prefix.start()]
        if not re.search(r"\d\s*$", before):
            return prefix.start(), c.end
    if ABBREVIATION.search(c.text) and c.right.startswith("."):
        return c.start, c.end + 1
    suffix = RATE.match(c.right)
    if not suffix and c.text[-1].isdigit():
        suffix = UNIT.match(c.right)
    if suffix:
        return c.start, c.end + suffix.end()
    for parts in PARTS.finditer(c.message):
        if parts.start() <= c.start and c.end <= parts.end() and parts[0] != c.text:
            return parts.span()
    return None


def _extended(c):
    if bounds := _bounds(c):
        complete = replace(c, start=bounds[0], end=bounds[1])
        if not excluded(complete):
            return complete.text
    return None


def refine_span(chat, group, scores, answer):
    """Для пропущенных цен требуем одновременно маркер суммы и оценку от 0,25."""
    best = (-1.0, answer)
    for c, score in zip(group, scores, strict=True):
        if score <= best[0] or excluded(c):
            continue
        if answer != "NONE":
            # Одна строка встречается в разных контекстах. Берём самый уверенный.
            if c.text == answer:
                best = (score, _extended(c) or answer)
        elif score >= 0.25 and (extended := _extended(c)):
            best = (score, extended)
    return best[1]
