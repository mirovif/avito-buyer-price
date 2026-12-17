"""Отличаем собственную ставку от обсуждения уже названной продавцом суммы."""

import re

from prices import HIDDEN, PRICE, amount, can_promote, choose, excluded

DECLINE = re.compile(
    r"^\W*(?:(?:это|я|мы|мне|для (?:нас|меня)|точно|у меня|объективно)\s+){0,3}"
    r"(?:не\s*(?:интерес\w*|выгод\w*|надо|готов\w*|могу|потян\w*|устро\w*|подойд\w*|дам|буду|цена)"
    r"|дорог\w*|много\w*|высок\w*|нету|перебор|слишком)\b",
    re.IGNORECASE,
)
BOUND = re.compile(r"\b(?:больше|выше|ниже|меньше|дороже|до)\s*$", re.IGNORECASE)
INTENT = re.compile(
    r"\b(?:готов|соглас|дава|отдад|продад|возьм|заб[еи]р|купл|приед|приех|сдела|предлаг|предлож"
    r"|договор|пойд|уступ|рассчитыв|улож|рассмотр|напиш|подойд|устраива|услови)\w*\b"
    r"|\b(?:да|дадите|отдашь|беру|купить|максимум|бюджет|вариант|дал|есть|устроит|может|если"
    r"|хорошо|больше|выше|дороже|сойд[её]мся|потолок)\b",
    re.IGNORECASE,
)
ACCEPT = re.compile(
    r"(?:но |вс[её] же )(?:давайте|соглас|беру|подходит|забер|устроит|готов)", re.IGNORECASE
)


def _scale(value):
    """Сравниваем и сокращённые записи, например «80 тысяч» и «80»."""
    for _ in range(3):
        if value < 1000:
            break
        value /= 1000
    return round(value, 4)


def _is_quote(candidate, score):
    left, right = candidate.left, candidate.right
    # «Больше 500 не готов» задаёт предел. «500 не устроит?» может быть офертой.
    if (
        DECLINE.search(right)
        and not BOUND.search(left)
        and "?" not in right[:28]
        and not ACCEPT.search(right)
    ):
        return True
    if score >= 0.65 or candidate.upper or not (left.strip() or right.strip()):
        return False
    return not INTENT.search(left[-35:] + " " + right[:35]) and not re.search(
        r"\bлучше(?: конечно)?\s*$", left, re.IGNORECASE
    )


def rank_scores(chat, group, scores, threshold=0.4):
    """Исключаем повторы продавца и учитываем небольшие повышения ставки."""
    previous = {}
    for i, message in enumerate(chat.messages):
        if message.seller:
            for match in PRICE.finditer(HIDDEN.sub(" ", message.text)):
                previous.setdefault(_scale(amount(match[0])), i)
    updated = []
    prior_turn, prior_value = -1, 0
    for candidate, score in zip(group, scores, strict=True):
        value = _scale(candidate.value)
        first = previous.get(value)
        if excluded(candidate) or (
            first is not None and first < candidate.index and _is_quote(candidate, score)
        ):
            score = 0.0
        elif score >= threshold:
            prior_turn, prior_value = candidate.index, value
        elif (
            score >= 0.25
            and candidate.index > prior_turn
            and prior_value < value <= prior_value * 1.1
            and can_promote(candidate)
        ):
            # «За 30 тысяч?» → «Тогда 32». Такая поправка не запускает цепочку повышений.
            score = threshold
        updated.append(score)
    return updated


def rank_offers(chat, group, scores, answer, threshold=0.4):
    """Пересчитываем максимум с учётом истории предложений."""
    if answer == "NONE":
        return answer
    return choose(group, rank_scores(chat, group, scores, threshold), threshold)
