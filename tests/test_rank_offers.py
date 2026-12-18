import unittest

from prices import candidates
from tests.test_solution import dialogue


class RankingTest(unittest.TestCase):
    def test_explicit_agreement_survives_repeated_price(self):
        from models import predict

        chat = dialogue("Могу за 500", "За 900", "900 дорого, но давайте")
        self.assertEqual(predict([candidates(chat)], [0.8, 0.8], 0.4, "context"), ["900"])

    def test_raise_does_not_convert_time_or_deposit(self):
        from models import predict

        for reply, expected in [
            ("В 12 часов", "11 тыс"),
            ("Залог 12 тысяч", "11 тыс"),
            ("Комиссия 12%", "11 тыс"),
            ("12 смогу отдать", "12"),
        ]:
            with self.subTest(reply=reply):
                group = candidates(dialogue("Готов за 11 тыс", "Посмотрим", reply))
                self.assertEqual(predict([group], [0.7, 0.3], 0.4, "context"), [expected])

    def test_raise_in_a_later_message(self):
        from rank_offers import rank_offers

        chat = dialogue("Готов за 30 тысяч", "Нет", "Тогда 32")
        group = candidates(chat)
        self.assertEqual(rank_offers(chat, group, [0.8, 0.3], "30 тысяч"), "32")
        self.assertEqual(rank_offers(chat, group, [0.8, 0.1], "30 тысяч"), "30 тысяч")
        chat = dialogue("За 30, за двоих 60")
        self.assertEqual(rank_offers(chat, candidates(chat), [0.8, 0.3], "30"), "30")

    def test_seller_price_does_not_replace_buyers_offer(self):
        from rank_offers import rank_offers, rank_scores

        chat = dialogue("Готов за 70", "Цена 85 тысяч", "За 85 мне дороговато")
        group = candidates(chat)
        scores = [0.8, 0.9]
        self.assertEqual(rank_scores(chat, group, scores), [0.8, 0.0])
        self.assertEqual(scores, [0.8, 0.9])
        self.assertEqual(rank_offers(chat, group, scores, "85"), "70")

    def test_weak_quote_needs_acceptance(self):
        from rank_offers import rank_offers

        for reply, result in [
            ("1500 за час?", "NONE"),
            ("Меня устраивает 1500", "1500"),
            ("За 1500 заберу", "1500"),
            ("Да, за 1500", "1500"),
            ("1500 не устроит?", "1500"),
            ("1500 выходит за рамки бюджета", "NONE"),
            ("На 1500 не сойдёмся?", "1500"),
            ("Лучше 1500", "1500"),
            ("1500 потолок", "1500"),
            ("Договорились, 1500", "1500"),
            ("1500", "1500"),
            ("Больше 1500 не готов платить", "1500"),
        ]:
            with self.subTest(reply=reply):
                chat = dialogue("Сколько?", "Полторы тысячи, 1 500 руб", reply)
                self.assertEqual(rank_offers(chat, candidates(chat), [0.5], "1500"), result)

    def test_later_seller_price_cannot_suppress_earlier_offer(self):
        from rank_offers import rank_offers

        chat = dialogue("За 3000?", "3000 мало")
        self.assertEqual(rank_offers(chat, candidates(chat), [0.5], "3000"), "3000")

    def test_never_restore_rejected_or_explicit_fee(self):
        from rank_offers import rank_offers

        chat = dialogue("100 за доставку", "Цена 2000", "2000 дорого")
        group = candidates(chat)
        self.assertEqual(rank_offers(chat, group, [0.9, 0.8], "2000"), "NONE")
        self.assertEqual(rank_offers(chat, group, [0.9, 0.8], "NONE"), "NONE")
