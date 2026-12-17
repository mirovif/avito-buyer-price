"""Услуги. Различаем бюджет на работу и цену из прошлой сделки."""

import re

from prices import can_promote, choose, excluded

# Проверяем ближайшие слова, чтобы другое число в сообщении осталось доступным.
PAST = re.compile(
    r"\b(?:купил[аи]?|покупал[аи]?|продал[аи]?|брал[аи]?|заплатил[аи]?)"
    r"(?:\s+[а-яё]+){0,3}\s+за\s*$"
)
REJECTED = re.compile(
    r"^\s*(?:дорого(?:вато)?|мало|берут|делают|стоит|верно)\b"
    r"(?![ ,]+(?:но )?(?:давайте|соглас|устроит))"
)
BUDGET = re.compile(
    r"\b(?:бюджет(?:\s+[а-яё]+){0,3}|лимит|расс?читыва\w* на|желаемая цена|"
    r"соглас(?:ен|на|ны) на|цена до|по цене|могу предложить|в пределах|ближе к|"
    r"уложиться (?:в|за)|цену вижу в|оплата|сойд[её]мся за)[\s:—-]*$"
)
WILLING = re.compile(
    r"^[\s,]*(?:(?:не )?сойд[её]мся|договоримся|уложить?ся|крайняя цена|"
    r"готов[аы]? (?:платить|оплатить|согласиться)|на руки|потолок|хотел[аи]? бы|бы дал[аи]?)\b"
)
REQUEST = re.compile(
    r"\b(?:(?:можете|можно|сможете|хочу|хотел[аи]?|готов[аы]?|хотя бы|например)\b.{0,50}\bза|"
    r"в районе|по сумме(?: ориентировочно)?|на сумму|не больше|стоимость|сторговались на)"
    r"\s*[-+~:]*\s*$"
)
ASKED = re.compile(
    r"\b(?:бюджет|какую сумму|сколько (?:вы )?хот|сколько денег|какой ценник|"
    r"желаем\w* цен|ожидаем\w* цен|ваша цена|расс?читыва|какая цена)"
)


def _accept(c, score, threshold, fallback):
    if score < 0.05:
        return False
    left, right = c.left.lower(), c.right.lower()
    before = c.chat.messages[c.index - 1] if c.index else None
    seller = before.text.lower() if before and before.seller else ""
    # Вопрос, повторяющий названную продавцом цену, сам по себе не ставка.
    echo = (
        not left.strip()
        and right.strip() == "?"
        and re.search(rf"(?<!\d){re.escape(c.text.lower())}(?!\d)", seller)
    )
    past = PAST.search(left) and not re.search(r"\b(?:бы|уступите|не продали)\b", left)
    if excluded(c) or past or REJECTED.match(right) or echo:
        return False
    if re.match(r"^\s*не сойд[её]мся\b", right) and "?" not in re.split(r"[.!]", right)[0]:
        return False
    if score >= threshold:
        return True
    if c.value <= 1 or not can_promote(c):
        return False
    if BUDGET.search(left) or WILLING.match(right):
        return True
    # Общие сигналы разрешаем, только если нет более уверенной цены.
    reply = ASKED.search(seller) and "скидк" not in seller and left.strip() in ("", "за", "на", "до")
    return fallback and score >= 0.15 and bool(REQUEST.search(left) or reply)


def adjust_services(chat, group, scores, answer, threshold=0.4, infer_scale=True):
    """Снижаем порог при явном намерении и отсекаем сообщения о прошлой покупке."""
    if chat.vertical != "Services" or not group:
        return answer
    # Сохраняем исходные оценки для выбора между равными суммами.
    revised = [
        score if _accept(c, score, threshold, answer == "NONE") else -1
        for c, score in zip(group, scores, strict=True)
    ]
    return choose(group, revised, 0.0, infer_scale=infer_scale)
