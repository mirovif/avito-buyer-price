"""Exact-match macro-F1 and aggregate reporting for held-out chats."""

from models import CATEGORIES
from run import macro
from solution import evaluate


def metrics(chats, answers):
    stats = evaluate(chats, answers)
    return {"macro": macro(stats), **{k: stats[k].f1 for k in CATEGORIES}}


def summary(label, chats, answers):
    result = metrics(chats, answers)
    print(label + " | " + " ".join(f"{k}={v:.5f}" for k, v in result.items()), flush=True)
    return result
