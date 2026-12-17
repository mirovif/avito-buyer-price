"""Общий интерфейс для правил и моделей. На входе — фрагменты покупателя."""

from hashlib import blake2b

from intent import select_price
from prices import HIDDEN, choose, excluded, rule_score

CATEGORIES = {
    "Goods": "товары",
    "Transport": "транспорт",
    "Realty": "недвижимость",
    "Services": "услуги",
}


def split_train(chats):
    # Один ID всегда попадает в одну и ту же часть, независимо от порядка строк.
    train, dev = [], []
    for chat in chats:
        digest = blake2b(chat.chat_id.encode(), digest_size=4).digest()
        (dev if int.from_bytes(digest, "big") % 5 == 0 else train).append(chat)
    return train, dev


def clean(text):
    return " ".join(HIDDEN.sub(" ", text).replace("[MASK]", "").split())


def context(c):
    """Сначала показываем модельный пример, затем ближайшие реплики с ролями."""
    messages = c.chat.messages
    category = CATEGORIES[c.chat.vertical]
    left, right = clean(c.left)[-75:], clean(c.right)[:75]
    segments = [f"{category}. {left} [MASK] {c.text} {right}"]
    for i in [c.index + 1, c.index - 1]:
        if 0 <= i < len(messages):
            role = "продавец" if messages[i].seller else "покупатель"
            text = clean(messages[i].text)
            segments.append(f"{role} {text[:80] if i > c.index else text[-80:]}")
    return " [SEP] ".join(segments)


def predict(groups, scores, threshold, strategy, *, filter_fees=True, infer_scale=True):
    answers = []
    offset = 0
    for group in groups:
        raw = scores[offset : offset + len(group)]
        offset += len(group)
        if strategy == "context":
            answers.append(select_price(group, raw, threshold, infer_scale))
            continue
        probs = [
            -1.0 if filter_fees and p >= threshold and excluded(c) else p
            for c, p in zip(group, raw, strict=True)
        ]
        if strategy == "amount":
            answer = choose(group, probs, threshold, infer_scale=infer_scale)
        elif strategy == "score":
            best = max(zip(probs, range(len(group))), default=(-1, 0))
            answer = group[best[1]].text if best[0] >= threshold else "NONE"
        else:
            raise ValueError(strategy)
        answers.append(answer)
    if offset != len(scores):
        raise ValueError("Разное число оценок и кандидатов")
    return answers


def select(name):
    if name == "rules":
        return lambda train, test: [rule_score(c) for c in test]
    if name == "bert":
        from tinybert import score_bert

        return score_bert
    from tabular import score_boost, score_linear

    return {"boost": score_boost, "linear": score_linear}[name]
