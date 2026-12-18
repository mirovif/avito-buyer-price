"""Experimental colloquial amounts; original generator and caches stay intact."""

import re
from prices import HIDDEN,Offer,candidates

PAIR = re.compile(r"\b(?:пару|пара)\s+(?:тыс(?:яч[аиу]?)?\.?|тыщ[аиу]?|тыр|т\.?)(?:\s*(?:руб(?:лей|ля)?|р\.?|₽))?(?![а-яёa-z\d])",re.I)
MILLION_FIRST = re.compile(r"\b(?:миллион|млн|мил)\.?\s*(\d{1,3})(?!\d)(?:\s*тыс(?:яч[аиу]?)?\.?)?(?![а-яёa-z\d])",re.I)


def extended_candidates(chat):
    result = list(candidates(chat))
    seen = {(c.index,c.start,c.end) for c in result}
    for i,message in enumerate(chat.messages):
        if message.seller:
            continue
        hidden = [m.span() for m in HIDDEN.finditer(message.text)]
        for pattern in (PAIR,MILLION_FIRST):
            for match in pattern.finditer(message.text):
                if any(match.start()<b and match.end()>a for a,b in hidden):
                    continue
                key = (i,match.start(),match.end())
                if key in seen:
                    continue
                if pattern is PAIR:
                    value = 2000.
                else:
                    digits = match[1]
                    value = 1e6+int(digits)*(1e5 if len(digits)==1 else 1e3)
                result.append(Offer(chat,*key,value))
                seen.add(key)
    return sorted(result,key=lambda c:(c.index,c.start,c.end))
