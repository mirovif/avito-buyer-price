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
    value: float
    # Диапазон хранит координаты всего выражения и отдельно выбранной границы.
    interval: tuple[int, int] | None = None

    @property
    def upper(self):
        return self.interval is not None

    @property
    def message(self):
        return self.chat.messages[self.index].text

    @property
    def text(self):
        return self.message[self.start : self.end]

    @property
    def left(self):
        return self.message[: self.interval[0] if self.interval else self.start]

    @property
    def right(self):
        return self.message[self.interval[1] if self.interval else self.end :]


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
MEASURE = re.compile(
    r"^\s*(?:[:/]\d|%|час|дн|ден[ья]|метр|(?:к[вгм]|см|шт|мм)\b|штук|человек|месяц|минут|недел|числа\b)",
    re.IGNORECASE,
)
ACCEPT = re.compile(r"\bсоглас(?:ен|на|ны)\s+на\s*$", re.IGNORECASE)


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
        suffix = text[match.end() :].lstrip()
        # 1,250 млн = 1 250 000. В 1.250.000 точки разделяют группы разрядов.
        explicit_decimal = re.match(MILLION, suffix) or ("," in match[0] and re.match(THOUSAND, suffix))
        if not (explicit_decimal and re.fullmatch(r"\d{1,2}\.\d{3}", digits)):
            digits = re.sub(r"\.(?=\d{3}(?:\.|$))", "", digits)
        value = float(digits)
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


def range_value(text, other):
    """В «20–10 тыс» обе границы в тысячах, в «900–1,2 млн» масштабы разные."""
    value = amount(text)
    if not re.fullmatch(NUMBER, text):
        return value
    ref = amount(other)
    if value < 100 and re.fullmatch(r"\d{1,2}(?:[.,]\d+)?\s*" + THOUSAND, other, re.IGNORECASE):
        return value * 1000
    if ref < 1000:
        return value
    for multiplier in (1_000_000, 1_000):
        if ref / 3 <= value * multiplier <= ref * 3:
            return value * multiplier
    return value


def candidates(chat: Chat) -> list[Offer]:
    result = []
    for i, msg in enumerate(chat.messages):
        if msg.seller:
            continue
        # Разделитель сохраняет смещения и не даёт склеить цены через <NAME>.
        masked = HIDDEN.sub(lambda m: "\ufffc" * len(m[0]), msg.text)
        matches = list(PRICE.finditer(masked))
        pos = 0
        while pos < len(matches):
            first = matches[pos]
            pos += 1
            left = first.start()
            last = first
            if pos < len(matches):
                second = matches[pos]
                gap = msg.text[first.end() : second.start()]
                # В «За 500 — 1200 за доставку» вторая сумма может быть больше.
                # Компактное «500–700 за доставку» по-прежнему один диапазон.
                separate_fee = (
                    bool(FEE_AFTER.search(msg.text[second.end() :]))
                    and (OFFER.search(msg.text[:left]) or ACCEPT.search(msg.text[:left]))
                    and (amount(first[0]) > amount(second[0]) or re.fullmatch(r"\s+—\s+", gap))
                )
                if RANGE.fullmatch(gap) and not separate_fee:
                    last = second
                    pos += 1
            if last is first:
                result.append(Offer(chat, i, left, first.end(), amount(first[0])))
            else:
                a = range_value(first[0], last[0])
                b = range_value(last[0], first[0])
                high = first if a > b else last
                result.append(Offer(chat, i, *high.span(), max(a, b), (left, last.end())))
    return result


def choose(items: list[Offer], scores, threshold: float, *, infer_scale=True) -> str:
    best = (0.0, -1.0, "NONE")
    for candidate, score in zip(items, scores, strict=True):
        if score < threshold:
            continue
        value, text = candidate.value, candidate.text
        # После «3,4 млн» покупатель может повысить цену до «3,5».
        # Для близких предложений без суффикса проверяем пропущенную разрядность.
        if (
            infer_scale
            and best[0] >= 1000
            and not candidate.upper
            and re.fullmatch(r"\d+(?:[,.]\d+)?", text)
            and not re.search(r"\b(?:за|на)\s+[а-яё]+\s*$", candidate.left, re.IGNORECASE)
        ):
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
    r"[\s:—–-]*(?:(?:на|от|в размере|составит|стоит|будет|ещё|еще)\s+)?$"
    r"|\bдоставк[ау]\s+за\s*$",
    re.IGNORECASE,
)
FEE_AFTER = re.compile(
    r"^\s*\.?\s*(?:за доставку|на доставку|скидк[ауи]|доплат[ауые]|не (?:возьму|куплю|заберу|потяну)|"
    r"не готов[аы]? (?:купить|брать|забрать))\b",
    re.IGNORECASE,
)


def excluded(c: Offer) -> bool:
    if re.search(r"\bне соглас(?:ен|на|ны) на\s*$", c.left, re.IGNORECASE):
        return True
    if re.search(
        r"\b(?:бюджет|расходы|цена) на (?:доставку|пересылку|комиссию)\s*(?:до|от)?\s*$",
        c.left,
        re.IGNORECASE,
    ):
        return True
    if re.search(r"\b(?:выше|больше|дороже)\s*$", c.left, re.IGNORECASE) and re.match(
        r"^\s*не (?:потяну|готов[аы]?|дам|осилю)\b", c.right, re.IGNORECASE
    ):
        return False
    return bool(FEE_BEFORE.search(c.left) or FEE_AFTER.search(c.right))


def can_promote(c: Offer) -> bool:
    return not (
        excluded(c)
        or MEASURE.search(c.right)
        or re.search(r"\b(?:залог|комисси[яю])\W*$", c.left, re.IGNORECASE)
        or (c.chat.vertical == "Services" and c.text.lower().endswith(("м", "мл")))
    )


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
