import unittest

from models import context, predict, select, split_train
from prices import candidates
from run import blend, calibrate, paired_interval
from test_solution import dialogue


class ContextTest(unittest.TestCase):
    def test_descending_range(self):
        for phrase, target in [
            ("Бюджет 230 000–200 000", "230 000"),
            ("Бюджет 12–10 тыс", "12"),
            ("Могу 800–1 млн", "1 млн"),
            ("Бюджет 450.000–470", "470"),
        ]:
            items = candidates(dialogue(phrase))
            self.assertEqual(predict([items], [0.9], 0.3, "amount"), [target])

    def test_explicit_fee_even_when_score_is_high(self):
        examples = [
            ("Скидку 500 рублей сделаете?", "NONE"),
            ("Доставка за 500?", "NONE"),
            ("500 за доставку?", "NONE"),
            ("Обмен с доплатой 5000 рублей?", "NONE"),
            ("Могу доплатить 2000 при обмене", "NONE"),
            ("Предлагаю 800 и ещё 1000 за доставку", "800"),
            ("С доставкой за 15 000 отдадите?", "15 000"),
            ("Скинете до 4500?", "4500"),
            ("За 4к не готов купить", "NONE"),
            ("Не больше 3000", "3000"),
        ]
        for phrase, target in examples:
            items = candidates(dialogue(phrase))
            for strategy in ("amount", "score"):
                with self.subTest(phrase=phrase, strategy=strategy):
                    self.assertEqual(predict([items], [0.99] * len(items), 0.3, strategy), [target])

    def test_blend(self):
        self.assertEqual(list(blend([0.25, 0.75], [0.5, 1])), [0.375, 0.875])
        with self.assertRaises(ValueError):
            blend([0.5], [0.5, 0.5])

    def test_seller_context(self):
        from tabular import negotiation

        chat = dialogue(
            "Здравствуйте", "На какой бюджет рассчитываете?", "35 тысяч", "Минимум 40", "Могу до 38"
        )
        first, last = candidates(chat)
        self.assertTrue(negotiation(first)["seller_asks"])
        self.assertTrue(negotiation(first)["later_offer"])
        self.assertFalse(negotiation(last)["later_offer"])
        self.assertTrue(negotiation(last)["seller_number_before"])

    def test_select_threshold_on_dev(self):
        chats = [dialogue("За 10", target="10"), dialogue("Нужно 20 штук")]
        groups = [candidates(c) for c in chats]
        cutoff, strategy = calibrate(chats, groups, [0.4, 0.26])
        self.assertTrue(0.26 < cutoff <= 0.4)
        self.assertEqual(strategy, "amount")

    def test_paired_bootstrap(self):
        chats = [dialogue("10", target="10"), dialogue("20", target="20")]
        perfect = ["10", "20"]
        self.assertEqual(tuple(paired_interval(chats, perfect, perfect)), (0, 0))
        self.assertEqual(tuple(paired_interval(chats, perfect, ["NONE", "NONE"])), (1, 1))

    def test_speaker_and_anchor(self):
        chat = dialogue("За 10?", "Хочу 15", "Могу 13, если с доставкой")
        first, last = candidates(chat)
        self.assertIn("15", context(first))
        self.assertIn("15", context(last))
        self.assertEqual(context(last).count("[MASK]"), 1)
        self.assertIn("[MASK] 13", context(last))

    def test_disjoint_split(self):
        from dataclasses import replace

        chats = [replace(dialogue(str(i)), chat_id=str(i)) for i in range(60)]
        train, dev = split_train(chats)
        self.assertTrue(train and dev)
        self.assertEqual(len(train) + len(dev), 60)
        self.assertFalse(set(train) & set(dev))

    def test_decoders(self):
        items = [candidates(dialogue("Есть 10 тысяч или 12 тысяч")), []]
        self.assertEqual(predict(items, [0.8, 0.6], 0.5, "score"), ["10 тысяч", "NONE"])
        self.assertEqual(predict(items, [0.8, 0.6], 0.5, "amount"), ["12 тысяч", "NONE"])

    def test_linear_and_boost(self):
        batch = [dialogue("За 100 отдадите?", target="100"), dialogue("Нужно 10 штук")] * 40
        train = [x for chat in batch for x in candidates(chat)]
        for model in ["linear", "boost"]:
            scores = select(model)(train, train[:2])
            self.assertEqual(len(scores), 2)
            self.assertGreater(scores[0], scores[1])
