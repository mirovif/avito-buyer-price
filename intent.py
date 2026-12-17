"""Проверки смысла ближайших к цене слов. Диалог остаётся единицей выбора."""

import re

from prices import can_promote, choose
from rank_offers import ACCEPT, BOUND, rank_scores
from service_context import adjust_services
from span_refine import refine_span

PAST = re.compile(
    r"\b(?:наш[её]л|нашл[аи]|покупал[аи]?|купил[аи]?|брал[аи]?|взял[аи]?|продал[аи]?|"
    r"мне (?:\w+ ){0,3}предл[оа]жили|предлагали|другие предложили|выставляли|отдавал[аи]?)"
    r"(?:\s+[а-яё]+){0,3}\s+за\s*$"
)
DENIED = re.compile(
    r"^\W*(?:(?:это|мне|я|нам|уже|просто|точно|для меня|слишком)\s+){0,3}"
    r"(?:не (?:потяну|готов[аы]?|возьму|смогу|осилю|по карману|интересно|буду|могу|отдам|хочу)"
    r"|неинтересно|дорого(?:вато)?|многовато|много|перебор|выходит за рамки|нет,? спасибо)\b"
)
NOT_OFFER = re.compile(
    r"\b(?:скин(?:ете|ешь|уть)|сбросите|скидк[аиу]|доплат[ауые]?|доплачу|доплатить)"
    r"(?:\s+(?:на|ещ[её]|хотя бы|предлагаю))?\s*$"
    r"|\b(?:дороговато|дорого|не могу|не осилю|не хочу|не интересно|не готов[аы]?) за\s*$"
)
FUNDS = re.compile(
    r"\b(?:бюджет(?:а|ом)?|потолок|расс?читыва\w*|планиру[юе]\w*|на руках|"
    r"в пределах|готов[аы]? (?:заплатить|купить|отдать|платить)|"
    r"уложи[тм]\w*|хватит денег|цена до|куплю|предлагаю|могу предложить)"
    r"(?:\s+(?:до|на|в|за|по|около|примерно|у меня|на \w+ до|в районе))?[\s:~+.,–—-]*$"
)
ACTION = re.compile(
    r"^\W*(?:предлагаю|даю|заберу|куплю|возьму|готов[аы]? (?:купить|заплатить|отдать)|"
    r"могу (?:дать|предложить|купить)|ничего больше|предел|это максимум|край|потолок|"
    r"на руках|наличк[аи]|(?:не )?сойд[её]мся|договоримся|уложи[тм]\w*|можно подумать|"
    r"(?:это )?норм(?:а|ально)|вполне приемлемо)\b"
)
COMPARISON = re.compile(
    r"\b(?:берут|стоит у других|за это берут|бюджет [а-яё ]{0,30}был|сейчас продают по|"
    r"приедут смотреть за|другие (?:мастера )?предлагают|кто согласится за)\s*$"
)


def has_funds(left, right):
    return bool(
        re.search(r"\b(?:могу|можем) позволить себе\s*$", left)
        or (re.search(r"\bу (?:меня|нас)\s*$", left) and re.match(r"\s+(?:есть|на руках)\b", right))
        or re.match(r"^\W*(?:сейчас |всего )?(?:у меня |у нас )?на руках\b", right)
    )


def request(left, right):
    return bool(
        re.search(r"\bза\s*$", left)
        and re.match(
            r"^(?:ка\b)?\W*(?:\w+ ){0,2}(?:договориться|сделать|продать|сдать|отдадите|продадите|сможете)\b",
            right,
        )
    )


def contextual_score(c, score, threshold):
    if score < 0.05:
        return score
    left, right = c.left.lower()[-65:], c.right.lower()[:65]
    limit = BOUND.search(left)
    if not limit and (
        (DENIED.search(right) and "?" not in right[:30] and not ACCEPT.search(right))
        or NOT_OFFER.search(left)
        or (PAST.search(left) and not re.search(r"\b(?:бы|уступите|не продали)\b", left))
        or COMPARISON.search(left)
        or re.search(r"\bдо конца\s*$", left)
        and 1900 <= c.value <= 2100
        or re.match(r"^\W*(?:доплачу|доплатить|в качестве доплаты)\b", right)
    ):
        return 0.0
    if c.value < 10 and not re.search(r"\b(?:за|на|по)\s*$", left) and c.chat.vertical != "Realty":
        return score
    if not can_promote(c) or re.search(r"\b(?:итого|натяжной|установить) потолок\s*$", left):
        return score
    if has_funds(left, right) or (score >= 0.20 and request(left, right)):
        return max(threshold, score)
    if score >= 0.14 and (FUNDS.search(left) or ACTION.match(right)):
        return max(threshold, score)
    return score


def select_price(group, scores, threshold, infer_scale=True):
    if not group:
        return "NONE"
    chat = group[0].chat
    revised = rank_scores(chat, group, scores, threshold)
    revised = [contextual_score(c, p, threshold) for c, p in zip(group, revised, strict=True)]
    answer = choose(group, revised, threshold, infer_scale=infer_scale)
    answer = adjust_services(chat, group, revised, answer, threshold, infer_scale)
    return refine_span(chat, group, revised, answer)
