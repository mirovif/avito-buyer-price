import tempfile
import unittest
from pathlib import Path

from prices import Chat, Message, amount, candidates, choose, rule_score
from solution import clean_train, evaluate, read_chats, write_answer


def dialogue(*lines, vertical="Goods", target="NONE"):
    return Chat(
        "007", vertical, tuple(Message(i % 2 == 1, line) for i, line in enumerate(lines)), target
    )


class ExtractionTest(unittest.TestCase):
    def test_boundaries_and_values(self):
        items = candidates(dialogue("За 12 <NAME-#7> 500"))
        self.assertEqual([x.text for x in items], ["12", "500"])
        self.assertEqual([(x.start, x.end) for x in items], [(3, 5), (16, 19)])
        self.assertEqual(amount("1,250 млн"), 1250000)
        self.assertEqual(amount("1.250.000"), 1250000)
        self.assertEqual(amount("2.500 рублей"), 2500)

    def test_composite_price(self):
        for price in ["1 млн 200", "миллион 200 тысяч", "1млн 200 тр", "1 200 000", "1,2 млн"]:
            items = candidates(dialogue(f"Есть {price} на руках"))
            self.assertEqual([x.text for x in items], [price])
            self.assertEqual(amount(price), 1200000)

    def test_exact_fragments(self):
        for phrase, price in [
            ("За 12,5к заберу?", "12,5к"),
            ("Ну максимум 13 тысяч.", "13 тысяч"),
            ("Потолок 1 200 000 руб.", "1 200 000 руб"),
            ("до 12 500 ₽?", "12 500 ₽"),
            ("За 25 Т.Р. куплю", "25 Т.Р."),
            ("Дам шесть сотен", "шесть сотен"),
            ("Бюджет 3,5 млн рублей", "3,5 млн рублей"),
            ("30тыс. руб. дадите?", "30тыс. руб"),
        ]:
            with self.subTest(phrase=phrase):
                self.assertEqual([x.text for x in candidates(dialogue(phrase))], [price])

    def test_ignore_seller_and_placeholders(self):
        chat = dialogue(r"Торг возможен, <PERSON_NAME-#1>? \uD83C\uDF38", "За 14 тысяч отдам", "Дорого")
        self.assertEqual(candidates(chat), [])

    def test_range(self):
        for phrase in ("От 8 до 12 тысяч", "Бюджет 8–12 тысяч", "8 - 12 тысяч"):
            offers = candidates(dialogue(phrase))
            self.assertEqual([x.text for x in offers], ["12 тысяч"])
            self.assertTrue(offers[0].upper)

    def test_short_followup(self):
        for first, last, expected in [
            ("3,4 млн", "3,5", "3,5"),
            ("220 т", "240", "240"),
            ("700.000", "750", "750"),
            ("3,4 млн", "3,5 тысячи", "3,4 млн"),
            ("3,4 млн", "350 рублей", "3,4 млн"),
            ("11 тысяч", "25", "11 тысяч"),
            ("12,5к", "12000", "12,5к"),
        ]:
            items = candidates(dialogue(f"Дам {first}", "Мало", f"Тогда за {last}"))
            self.assertEqual(choose(items, [0.8, 0.7], 0.5), expected)

    def test_maximum_above_threshold(self):
        chat = dialogue("Могу за 12,5к", "Хочу 15 тысяч", "Тогда за 12 000", "Нет", "Доставка 20 000")
        self.assertEqual(choose(candidates(chat), [0.8, 0.9, 0.05], 0.5), "12,5к")
        self.assertEqual(choose(candidates(chat), [0.1, 0.2, 0.3], 0.5), "NONE")
        self.assertEqual(choose([], [], 0.5), "NONE")

    def test_baseline(self):
        for phrase, expected in [
            ("За 500 заберу", "500"),
            ("Бюджет до 1 млн", "1 млн"),
            ("Доставка за 500?", "NONE"),
            ("Скидку 500 рублей сделаете?", "NONE"),
            ("Обмен с доплатой 5000 рублей?", "NONE"),
            ("Предлагаю 800", "800"),
        ]:
            items = candidates(dialogue(phrase, "Нет"))
            self.assertEqual(choose(items, list(map(rule_score, items)), 0.5), expected, phrase)


class FormatTest(unittest.TestCase):
    def test_invalid_side_is_not_a_buyer(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "test.csv").write_text(
                'chat_id,vertical,payload\n007,Goods,"[{""side"":null,""text"":""За 100""}]"\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "side"):
                read_chats(path, "test")

    def test_no_leakage_or_conflicting_labels(self):
        first = dialogue("За 10", target="10")
        second = dialogue("За 20", target="20")
        conflict = dialogue("За 20")
        duplicate = dialogue("За 30", target="30")
        cleaned = clean_train([first, second, conflict, duplicate, duplicate], [first])
        self.assertEqual(cleaned, [duplicate])

    def test_wrong_text_counts_twice(self):
        chats = [dialogue("12,5к", target="12,5к"), dialogue("300", target="300"), dialogue("привет")]
        stats = evaluate(chats, ["12500", "300", "NONE"])["Goods"]
        self.assertEqual((stats.correct, stats.predicted, stats.total, stats.f1), (1, 2, 2, 0.5))

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            (data / "test.csv").write_text(
                'chat_id,vertical,payload\n007,Goods,"[{""side"":false,""text"":""За 12,5к?""}]"\n',
                encoding="utf-8",
            )
            chats = read_chats(data, "test")
            path = data / "answer.csv"
            write_answer(path, chats, ["12,5к"])
            self.assertEqual(path.read_text(encoding="utf-8"), 'chat_id,target_price\n007,"12,5к"\n')
            for invalid in ([""], ["12500"], [], ["none"]):
                with self.assertRaises(ValueError):
                    write_answer(path, chats, invalid)
            with self.assertRaises(ValueError):
                write_answer(path, chats * 2, ["NONE"] * 2)


if __name__ == "__main__":
    unittest.main()
