"""Два варианта оценки одинаковых фрагментов на CPU."""

import re
from math import log10

import lightgbm as lgb
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from models import clean, context
from prices import ACTION, EXTRA, NUMBER, OFFER, amount

DIGIT = re.compile(NUMBER)
MONEY = re.compile(r"[₽$€]|руб|тыс|млн|миллион|лям|[ктр]\b", re.IGNORECASE)
NEGATIVE = re.compile(
    r"дорог|отказ|не\s+(?:отдам|продам|устроит)|\bнет\b|мало|смешно|торг|миним|дешевле|цен[аеу]"
)
TRADE = re.compile(
    r"предл|уступ|торг|заб[ер]|куп|отда|отд[аё]|прода|возьм|бюджет|дам\b|готов|договор|беру"
)
NOT_PRICE = re.compile(r"скидк|доставк|доплат|залог|комисси|обмен|сброс|скин|сниз|аванс|предоплат")
MEASURE = re.compile(
    r"^\W*(?:шт|кг|км|мм|см|м2|кв|метр|соток|эт[а.]|литр|час|дн|день|лет|год|чел|минут|тонн|%)"
)
TIME = re.compile(r"\b(?:к|в|после|около|с)\s*$")
SYMBOL = re.compile(r"^[\s.,!?()\-:]*$")


def traits(c):
    """Форма суммы, её положение и контекст. Все признаки известны при предсказании."""
    left, right = clean(c.left).lower(), clean(c.right).lower()
    before = left[-45:]
    after = right[:45]
    local = f"{before} {after}"
    messages = c.chat.messages
    nxt = messages[c.index + 1 : c.index + 2]
    prev = messages[c.index - 1 : c.index] if c.index else ()
    reply = clean(nxt[0].text).lower() if nxt and nxt[0].seller else ""
    prompt = clean(prev[0].text).lower() if prev and prev[0].seller else ""
    other = [amount(x) for x in DIGIT.findall(local)]
    value = c.value
    return {
        "category": c.chat.vertical,
        "log_value": min(9, log10(1 + value)),
        "round_10": value % 10 == 0,
        "round_100": value % 100 == 0,
        "round_1000": value % 1000 == 0,
        "digits": sum(s.isdigit() for s in c.text),
        "money": bool(MONEY.search(c.text)),
        "words": not any(s.isdigit() for s in c.text),
        "decimal": bool(re.search(r"[.,]\d", c.text)),
        "spaces": " " in c.text,
        "range": c.upper,
        "offer": bool(OFFER.search(left)),
        "action": bool(ACTION.search(right)),
        "trade_left": bool(TRADE.search(before)),
        "trade_right": bool(TRADE.search(after)),
        "extra": bool(EXTRA.search(left)),
        "cost": bool(NOT_PRICE.search(local)),
        "measure": bool(MEASURE.search(c.right.lower())),
        "time": bool(TIME.search(left)),
        "budget": "бюджет" in left[-95:],
        "question": "?" in after,
        "starts": bool(SYMBOL.fullmatch(left)),
        "ends": bool(SYMBOL.fullmatch(right)),
        "before": min(len(left), 180),
        "after": min(len(right), 180),
        "words_before": len(left.split()),
        "words_after": len(right.split()),
        "other_numbers": len(other),
        "largest": value >= max(other, default=0),
        "prior_numbers": len(DIGIT.findall(left)),
        "later_numbers": len(DIGIT.findall(right)),
        "messages": len(messages),
        "turn": c.index,
        "turns_left": len(messages) - c.index - 1,
        "seller_reply": bool(reply),
        "reply_negotiation": bool(NEGATIVE.search(reply)),
        "reply_length": len(reply),
        "reply_numbers": bool(DIGIT.search(reply)),
        "reply_repeats": c.text.lower() in reply,
        "prompt_repeats": c.text.lower() in prompt,
        "prompt_negotiation": bool(NEGATIVE.search(prompt)),
    }


ASK = re.compile(r"сколько|бюджет|рассчитыв|предл[оа]|за какую|ваш[аиу]? цен|почем|хотит|да[её]те")
LIMIT = re.compile(
    r"хотел|планир|рассчит|думал|устрои|в район|предел|улож|до |потолок|максим|налич|на руках|только|не более|не больше|готов|вижу|мин[ие]м"
)
OTHER_PRICE = re.compile(
    r"наш[её]л|предлагали|других|стоит|дорог|покупал|указан|объявлен|написан|продан|купил|взял"
)
RESPONSE = re.compile(
    r"неинтерес|дешев|мало|низк|готов|отда|отказ|спасибо|дорог|торг|цен|миним|устро|нет|соглас|предл"
)


def negotiation(c):
    """События до и после кандидата, включая встречное предложение продавца."""
    messages = c.chat.messages
    before = messages[: c.index]
    after = messages[c.index + 1 :]
    prompt = next((clean(m.text).lower() for m in reversed(before) if m.seller), "")
    reply = next((clean(m.text).lower() for m in after if m.seller), "")
    left = clean(c.left).lower()[-60:]
    right = clean(c.right).lower()[:60]
    value = c.value
    nearby = DIGIT.findall(prompt + " " + reply)
    return {
        "seller_asks": bool(ASK.search(prompt)),
        "seller_number_before": bool(DIGIT.search(prompt)),
        "later_offer": any(not m.seller and DIGIT.search(clean(m.text)) for m in after),
        "prior_offer": any(not m.seller and DIGIT.search(clean(m.text)) for m in before),
        "counter": bool(RESPONSE.search(reply)),
        "limit_before": bool(LIMIT.search(left)),
        "limit_after": bool(LIMIT.search(right)),
        "reported": bool(OTHER_PRICE.search(left)),
        "expensive": bool(OTHER_PRICE.search(right[:28])),
        "repeat_other": any(amount(x) == value for x in nearby),
        "counter_higher": any(value < amount(x) <= value * 2 for x in nearby),
        "counter_lower": any(value / 2 <= amount(x) < value for x in nearby),
        "embedded": bool(c.left and c.left[-1].isalpha()),
    }


def matrices(train, test, features=traits):
    vectorizer = DictVectorizer(dtype=np.float32)
    a = vectorizer.fit_transform(features(c) for c in train)
    b = vectorizer.transform(features(c) for c in test)
    return a, b


def text_matrix(vectorizer, train, test):
    return vectorizer.fit_transform(train), vectorizer.transform(test)


def masked(c):
    return DIGIT.sub("Ч", context(c).lower().replace("[mask]", "ЦЕНА").replace("[sep]", "|"))


def score_linear(train, test):
    from sklearn.preprocessing import MaxAbsScaler

    train_text, test_text = [list(map(masked, items)) for items in (train, test)]
    chars = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=4, sublinear_tf=True)
    words = TfidfVectorizer(token_pattern=r"\w+|[?|!₽]", ngram_range=(1, 2), min_df=3)
    a, b = matrices(train, test)
    scaler = MaxAbsScaler()
    pairs = [
        (scaler.fit_transform(a), scaler.transform(b)),
        text_matrix(chars, train_text, test_text),
        text_matrix(words, train_text, test_text),
    ]
    x, y = [hstack(blocks, format="csr") for blocks in zip(*pairs)]
    labels = [c.text == c.chat.target for c in train]
    with threadpool_limits(limits=1):
        model = LogisticRegression(C=8, max_iter=500, random_state=42).fit(x, labels)
        return model.predict_proba(y)[:, 1]


def keywords(c):
    """Отмечаем сторону от суммы и ближайшие слова. Окончания усекаем."""
    left = re.findall(r"[а-яё]+", clean(c.left).lower())[-9:]
    right = re.findall(r"[а-яё]+", clean(c.right).lower())[:9]
    words = ["l" + w[:5] for w in left] + ["r" + w[:5] for w in right]
    if left:
        words.append("prev" + left[-1][:5])
    if right:
        words.append("next" + right[0][:5])
    return " ".join(words)


def score_boost(train, test, seeds=(42,)):
    a, b = matrices(train, test, lambda c: traits(c) | negotiation(c))
    counts = CountVectorizer(binary=True, min_df=15, dtype=np.float32)
    words_a, words_b = text_matrix(counts, map(keywords, train), map(keywords, test))
    x, y = hstack([a, words_a], format="csr"), hstack([b, words_b], format="csr")
    labels = np.array([c.text == c.chat.target for c in train], dtype=int)
    params = {
        "objective": "binary",
        "learning_rate": 0.055,
        "num_leaves": 21,
        "min_data_in_leaf": 14,
        "lambda_l2": 2,
        "feature_fraction": 0.8,
        "num_threads": 6,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    predictions = []
    for seed in seeds:
        model = lgb.train({**params, "seed": seed}, lgb.Dataset(x, label=labels), num_boost_round=180)
        predictions.append(model.predict(y, num_threads=6))
    return np.mean(predictions, axis=0)
