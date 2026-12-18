import unittest

from prices import candidates
from tests.test_solution import dialogue


class SpanTest(unittest.TestCase):
    def check(self, message, answer, expected, score=0.8):
        from span_refine import refine_span

        chat = dialogue(message)
        group = candidates(chat)
        self.assertEqual(refine_span(chat, group, [score] * len(group), answer), expected)

    def test_join_separated_digits(self):
        for phrase, answer, expected in [
            ("За 1’450 продадите?", "450", "1’450"),
            ("Согласен на 1'6", "1", "1'6"),
            ("Дам 175. 000 ₽", "175", "175. 000 ₽"),
            ("Хочу за 400:000р", "400", "400:000р"),
            ("За 2 млн 300.000?", "2 млн 300", "2 млн 300.000"),
        ]:
            with self.subTest(phrase=phrase):
                self.check(phrase, answer, expected)

    def test_currency_and_period(self):
        for phrase, answer, expected in [
            ("Бюджет 4,25 млн. руб., устроит?", "4,25 млн. руб", "4,25 млн. руб."),
            ("За 80 000 руб/мес.?", "80 000 руб", "80 000 руб/мес"),
            ("За 11+ КУ возьму", "11", "11+ КУ"),
            ("За 300 тысч?", "300", "300 тысч"),
            ("Предлагаю 3 милиона.", "3", "3 милиона"),
            ("За 85.тыс?", "85", "85.тыс"),
            ("Тогда тысяч за 8?", "8", "тысяч за 8"),
        ]:
            with self.subTest(phrase=phrase):
                self.check(phrase, answer, expected)

    def test_close_to_cutoff(self):
        self.check("Надо в тысяч 8 уложиться", "NONE", "тысяч 8", 0.32)
        self.check("Доставка тысяч за 8", "NONE", "NONE", 0.32)
        self.check("Скидка тысяч 8", "NONE", "NONE", 0.32)
        self.check("Скидка 1’200", "NONE", "NONE", 0.32)
        self.check("8.тыс за доставку", "NONE", "NONE", 0.32)
        self.check("Смотрю тысяч за 8", "NONE", "NONE", 0.04)

    def test_keep_message_boundaries_and_original_precision(self):
        for phrase, answer in [
            ("Хочу за 900 руб.", "900 руб"),
            ("За 30, к сожалению, не смогу.", "30"),
            ("Предлагаю 120, т.к. больше нет", "120"),
            ("За 550. К вечеру подъеду", "550"),
            ("Сниму за 30 к в месяц.", "30 к"),
            ("За 30 000 + счётчики?", "30 000"),
            ("Тогда 15 тысяч за 2 дня.", "15 тысяч"),
            ("Возьму за 1 800, 200 рублей за доставку.", "1 800"),
            ("До 16:00 за 12 тысяч готов", "12 тысяч"),
            ("За 20–30 тысяч?", "30 тысяч"),
            ("Может тысяч за 4000?", "4000"),
        ]:
            with self.subTest(phrase=phrase):
                self.check(phrase, answer, answer)

    def test_select_context_of_highest_score_for_same_digits(self):
        from span_refine import refine_span

        chat = dialogue("Тариф у других 650₽/час", "И что?", "Возьмёте 650₽?")
        self.assertEqual(refine_span(chat, candidates(chat), [0.05, 0.8], "650₽"), "650₽")

    def test_never_take_seller_units(self):
        from span_refine import refine_span

        chat = dialogue("Могу за 15", "15 тысч мало")
        self.assertEqual(refine_span(chat, candidates(chat), [0.7], "15"), "15")
