"""Поиск границ суммы. Все координаты относятся к исходному сообщению."""

import re
from dataclasses import dataclass
from typing import NamedTuple


class Message(NamedTuple):
    seller: bool
    text: str


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]
    target: str = "NONE"


@dataclass(frozen=True)
class Offer:
    chat: Chat
    index: int
    start: int
    end: int
    upper: bool

    @property
    def message(self):
        return self.chat.messages[self.index].text

    @property
    def text(self):
        return self.message[self.start : self.end]

    @property
    def left(self):
        return self.message[: self.start]

    @property
    def right(self):
        return self.message[self.end :]


# Служебные номера и буквальные escape-последовательности не относятся к торгу.
HIDDEN = re.compile(r"<[^<>\n]+>|\\u[\da-fA-F]{4}")
SPACE = r"[ \t\u00a0\u202f]"
NUMBER = rf"\d+(?:(?:{SPACE}+|[.,])\d{{3}}(?!\d))*(?:[.,]\d+)?"
WORDS = {
    word: n
    for n, word in enumerate(
        [
            "ноль",
            "один",
            "два",
            "три",
            "четыре",
            "пять",
            "шесть",
            "семь",
            "восемь",
            "девять",
            "десять",
            "одиннадцать",
            "двенадцать",
            "тринадцать",
            "четырнадцать",
            "пятнадцать",
            "шестнадцать",
            "семнадцать",
            "восемнадцать",
            "девятнадцать",
        ]
    )
}
WORDS.update(
    {
        "одну": 1,
        "две": 2,
        "полтора": 1.5,
        "полторы": 1.5,
        "двадцать": 20,
        "тридцать": 30,
        "сорок": 40,
        "пятьдесят": 50,
        "шестьдесят": 60,
        "семьдесят": 70,
        "восемьдесят": 80,
        "девяносто": 90,
        "сто": 100,
        "двести": 200,
        "триста": 300,
        "четыреста": 400,
        "пятьсот": 500,
        "шестьсот": 600,
        "семьсот": 700,
        "восемьсот": 800,
        "девятьсот": 900,
        "миллион": 1e6,
        "лям": 1e6,
        "тысячу": 1000,
        "тысяча": 1000,
        "тыщу": 1000,
        "сотку": 100,
        "полтинник": 50,
        "полмиллиона": 5e5,
    }
)
WORD = r"\b(?:" + "|".join(WORDS) + r")\b"
MILLION = r"(?:млн|миллион(?:а|ов)?|лям(?:а|ов)?|мил|мл|м|кк)"
THOUSAND = r"(?:тыс(?:яч[аиу]?)?|тыщ[аиу]?|тыр|[тtкk])"
UNIT = rf"(?:{MILLION}|{THOUSAND}|сотен|сотни)"
RUB = r"(?:руб(?:л(?:ей|я|ь))?|р|₽|\$|€)"
SUFFIX = rf"(?:{UNIT}\.?{SPACE}*{RUB}|{UNIT}|{RUB})(?![а-яёa-z])"
COMPOSITE = rf"(?:\d+{SPACE}*{MILLION}|\bмиллион|\bлям){SPACE}*\d{{2,3}}(?!\d)"
PRICE = re.compile(
    rf"(?:{COMPOSITE}|{NUMBER}|{WORD}(?:{SPACE}+{WORD}){{0,3}})"
    rf"(?:{SPACE}*(?:т\.{SPACE}*р\.|{SUFFIX}))?",
    re.IGNORECASE,
)
RANGE = re.compile(r"\s*(?:[-–—]+|до)\s*", re.IGNORECASE)


def candidates(chat: Chat) -> list[Offer]:
    result = []
    for i, msg in enumerate(chat.messages):
        if msg.seller:
            continue
        masked = HIDDEN.sub(lambda m: " " * len(m[0]), msg.text)
        matches = list(PRICE.finditer(masked))
        upper = False
        for pos, match in enumerate(matches):
            # В «от 10 до 15 тыс» единица может быть только у правой границы.
            if pos + 1 < len(matches) and RANGE.fullmatch(
                msg.text[match.end() : matches[pos + 1].start()]
            ):
                upper = True
                continue
            result.append(Offer(chat, i, match.start(), match.end(), upper))
            upper = False
    return result


def amount(text: str) -> float:
    """Числовая оценка только для сравнения. В CSV она не попадает."""
    text = re.sub(r"\s+", " ", text.lower())
    composite = re.match(COMPOSITE, text)
    if composite:
        parts = re.findall(r"\d+", composite[0])
        millions = int(parts[0]) if len(parts) == 2 else 1
        return millions * 1_000_000 + int(parts[-1]) * 1000
    match = re.match(NUMBER, text)
    if match:
        digits = match[0].replace(" ", "").replace(",", ".")
        digits = re.sub(r"\.(?=\d{3}(?:\.|$))", "", digits)
        value, suffix = float(digits), text[match.end() :].lstrip()
    else:
        value, suffix = 0, text
        for word in text.split():
            if word not in WORDS:
                break
            if word in ("миллион", "лям", "тысяча", "тысячу") and value:
                value *= WORDS[word]
            else:
                value += WORDS[word]
            suffix = suffix[len(word) :].lstrip()
    if re.match(MILLION, suffix):
        return value * 1_000_000
    if re.match(THOUSAND, suffix):
        return value * 1_000
    if suffix.startswith("сот"):
        return value * 100
    return value


def upper_price(c: Offer) -> tuple[float, str]:
    """Модель оценивает диапазон по правой границе. Проверяем порядок перед выдачей."""
    right = amount(c.text)
    if not c.upper:
        return right, c.text
    left = list(PRICE.finditer(HIDDEN.sub(lambda m: " " * len(m[0]), c.left)))[-1][0]
    value = amount(left)
    # Общая единица в «12–10 тыс» и сокращение в «450.000–470».
    if re.fullmatch(NUMBER, left):
        digits = re.match(NUMBER, c.text)
        if digits and amount(digits[0]) > 0:
            multiplier = right / amount(digits[0])
            if value < 2 * amount(digits[0]):
                value *= multiplier
    if re.fullmatch(NUMBER, c.text) and value > 0 and 0.5 * value <= right * 1000 <= 2 * value:
        right *= 1000
    return max((value, left), (right, c.text), key=lambda pair: pair[0])


def choose(items: list[Offer], scores, threshold: float) -> str:
    best = (0.0, -1.0, "NONE")
    for candidate, score in zip(items, scores, strict=True):
        if score < threshold:
            continue
        value, text = upper_price(candidate)
        # После «3,4 млн» покупатель может повысить цену до «3,5».
        # Для близких предложений без суффикса проверяем пропущенную разрядность.
        if best[0] >= 1000 and re.fullmatch(r"\d+(?:[,.]\d+)?", text):
            for scale in (1000, 1_000_000):
                if best[0] < value * scale <= best[0] * 1.25:
                    value *= scale
                    break
        best = max(best, (value, float(score), text))
    return best[2]


OFFER = re.compile(
    r"\b(?:за|по|до|дам|даю|предлагаю|предложу|максимум|бюджет|есть|потолок|на руках)"
    r"[\s:–—-]*$",
    re.IGNORECASE,
)
ACTION = re.compile(
    r"^\W*(?:заб|беру|возьм|куп|отда|отдаё|прод|соглас|уступ|договор|сда|смож|сдела|можно)",
    re.IGNORECASE,
)
EXTRA = re.compile(r"(?:доплат|скидк|доставк|залог|комисси)\w*[\s:–—-]*(?:за\s*)?$", re.IGNORECASE)

# «Доставка за 500» задаёт цену доставки. «С доставкой за 500» — цену всей покупки.
FEE_BEFORE = re.compile(
    r"\b(?:доставк[ауи]|доплат(?:[ауы]|ой|ить|им|ишь)|доплачу|скидк[ауи]|"
    r"скин(?:ете|уть)\s+на|сбросите\s+на|не готов(?:а)?\s+(?:купить\s+)?за)"
    r"[\s:—–-]*(?:(?:на|в размере|составит|стоит|будет)\s+)?$"
    r"|\bдоставк[ау]\s+за\s*$",
    re.IGNORECASE,
)
FEE_AFTER = re.compile(
    r"^\s*(?:за доставку|на доставку|скидк[ауи]|доплат[ауые]|не готов[аы]? (?:купить|брать|забрать))\b",
    re.IGNORECASE,
)


def excluded(c: Offer) -> bool:
    return bool(FEE_BEFORE.search(c.left) or FEE_AFTER.search(c.right))


def rule_score(c: Offer) -> float:
    if EXTRA.search(c.left):
        return 0.0
    return float(
        bool(
            OFFER.search(c.left)
            or ACTION.search(c.right)
            or c.upper
            or (not c.left.strip() and not c.right.strip(" .!?"))
        )
    )
