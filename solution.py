"""Чтение исходных данных, оценка и проверка файла для Stepik."""

import csv
import json
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

from prices import Chat, Message


@contextmanager
def source(path, name):
    if path.is_dir():
        with (path / name).open(encoding="utf-8-sig", newline="") as stream:
            yield stream
    else:
        with (
            ZipFile(path) as archive,
            archive.open(name) as raw,
            TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream,
        ):
            yield stream


def read_chats(path: Path, split: str) -> list[Chat]:
    chats = []
    with source(path, f"{split}.csv") as stream:
        for row in csv.DictReader(stream):
            payload = json.loads(row["payload"])
            if not isinstance(payload, list) or not all(
                isinstance(m, dict)
                and isinstance(m.get("side"), bool)
                and isinstance(m.get("text"), str)
                for m in payload
            ):
                raise ValueError(f"Ожидался список сообщений с полями side и text для {row['chat_id']}")
            messages = tuple(Message(m["side"], m["text"]) for m in payload)
            target = row["target"] if split != "test" else "NONE"
            chats.append(Chat(row["chat_id"], row["vertical"], messages, target))
    return chats


def clean_train(chats, holdout):
    """Исключаем совпадения с отложенной выборкой и неоднозначную разметку."""
    excluded = {chat.messages for chat in holdout}
    labels = defaultdict(set)
    for chat in chats:
        labels[chat.messages].add(chat.target)
    unique = {}
    for chat in chats:
        if chat.messages not in excluded and len(labels[chat.messages]) == 1:
            unique.setdefault(chat.messages, chat)
    return list(unique.values())


@dataclass
class Stats:
    correct: int = 0
    predicted: int = 0
    total: int = 0

    @property
    def f1(self):
        return 2 * self.correct / max(1, self.predicted + self.total)


def evaluate(chats, predictions):
    result = defaultdict(Stats)
    for chat, text in zip(chats, predictions, strict=True):
        stat = result[chat.vertical]
        stat.total += chat.target != "NONE"
        stat.predicted += text != "NONE"
        stat.correct += text != "NONE" and text == chat.target
    return dict(result)


def write_answer(path: Path, chats, predictions):
    ids = [chat.chat_id for chat in chats]
    if len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("Пустой или повторный chat_id")
    rows = [("chat_id", "target_price")]
    for chat, text in zip(chats, predictions, strict=True):
        if (
            not text
            or text != text.strip()
            or (text != "NONE" and not any(text in m.text for m in chat.messages if not m.seller))
        ):
            raise ValueError(f"Недопустимый ответ для {chat.chat_id}")
        rows.append((chat.chat_id, text))
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)
    with path.open(encoding="utf-8", newline="") as stream:
        if list(map(tuple, csv.reader(stream, strict=True))) != rows:
            raise ValueError("Содержимое CSV изменилось при записи")
