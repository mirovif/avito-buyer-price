import unittest

from models import context, predict, select, split_train
from prices import candidates
from run import blend, calibrate, paired_interval
from tests.test_solution import dialogue


class ContextTest(unittest.TestCase):
    def test_experience_and_budget(self):
        for text, scores, target in [
            ("Уже нашёл за 8000, у вас за 7000 возьму.", [0.6, 0.21], "7000"),
            ("Если не продали, уступите за 10 тысяч?", [0.8], "10 тысяч"),
            ("Ещё не продали уступите за 10 тысяч?", [0.8], "10 тысяч"),
            ("Бюджет в прошлом месяце был 12к, сейчас 9к", [0.74, 0.6], "9к"),
            ("В другом сервисе мне предложили за 5000", [0.63], "NONE"),
            ("Другие мастера берут 5000. Предлагаю 3900", [0.61, 0.8], "3900"),
            ("Планирую до 4500", [0.26], "4500"),
            ("У меня 4600 есть", [0.25], "4600"),
            ("За 2к сегодня сможем договориться?", [0.31], "2к"),
            ("За 20 можно подумать", [0.34], "20"),
            ("За 5000 можно сделать?", [0.32], "5000"),
            ("Можем позволить себе два миллиона", [0.08], "два миллиона"),
            ("Подойдёт до конца 2028 года", [0.7], "NONE"),
            ("Больше 4000 рублей отдавать не готов", [0.73], "4000 рублей"),
            ("Взял бы за 1200", [0.85], "1200"),
            ("Я бы купила за 1400", [0.91], "1400"),
            ("Если все 4 заберу", [0.2], "NONE"),
            ("На руках 15 числа будут деньги", [0.3], "NONE"),
            ("За 2 заберу", [0.21], "2"),
            ("В 12к уложимся?", [0.16], "12к"),
            ("Можно уложиться в 12 часов?", [0.16], "NONE"),
            ("Скинете 500р?", [0.6], "NONE"),
            ("Скинете до 500р?", [0.8], "500р"),
            ("За 9 тысяч не потяну. Готов за 7 тысяч.", [0.8, 0.61], "7 тысяч"),
            ("Дороговато за 30. За 25 заберу", [0.8, 0.19], "25"),
            ("Выше 30 не потяну", [0.81], "30"),
            ("За 8 тысяч это слишком много", [0.8], "NONE"),
            ("Потолок бюджета 5000", [0.18], "5000"),
            ("Бюджет на ремонт до 60 тыс", [0.22], "60 тыс"),
            ("На 3000 не сойдёмся?", [0.23], "3000"),
            ("Рассчитываю на 140, за 170 уже не возьму", [0.25, 0.9], "140"),
            ("За 1200 дорого, но давайте", [0.7], "1200"),
            ("В других местах мне предлагали за 1200", [0.52], "NONE"),
        ]:
            with self.subTest(text=text):
                group = candidates(dialogue(text))
                self.assertEqual(predict([group], scores, 0.4, "context"), [target])

    def test_repeated_target_is_not_unique_supervision(self):
        from run import repeated_targets

        rows = [
            dialogue("За 500, доставка 500", target="500"),
            dialogue("За 50", "Нет", "Тогда 75", target="75"),
            dialogue("За 300", "Нет", "300", target="300"),
        ]
        self.assertEqual(repeated_targets(rows, list(map(candidates, rows))), (2, 1))

    def test_overlap_audit_keeps_roles_and_turns(self):
        from run import overlap

        train = [dialogue("За 100?", "Нет")]
        val = [
            dialogue("ЗА  100?", "нет"),
            dialogue("За 300?", "Нет"),
            dialogue("Нет", "За 100?"),
            dialogue("За 100?", "Нет"),
        ]
        self.assertEqual(overlap(train, val), (1, 2, [0, 1, 3]))

    def test_seed_average(self):
        import numpy as np

        from tabular import score_boost

        rows = [dialogue(f"За {i} заберу", target=str(i)) for i in range(100, 160)]
        rows += [dialogue(f"Нужно {i} шт") for i in range(100, 160)]
        train = [candidates(r)[0] for r in rows]
        test = [candidates(dialogue("По 190 куплю"))[0]]
        first = score_boost(train, test, seeds=(42,))
        second = score_boost(train, test, seeds=(43,))
        np.testing.assert_allclose(score_boost(train, test, seeds=(42, 43)), (first + second) / 2)

    def test_error_types_do_not_double_count(self):
        from run import errors

        rows = [
            dialogue("100", target="100"),
            dialogue("Нужно 10 штук"),
            dialogue("Спрошу", target="100"),
            dialogue("Доставка 200", target="200"),
            dialogue("Предложу 99", target="99"),
            dialogue("За 5 или 7?", target="7"),
        ]
        answers = ["100", "10", "NONE", "NONE", "NONE", "5"]
        counts = errors(rows, list(map(candidates, rows)), answers)
        self.assertEqual(
            counts["Goods"], {"extra": 1, "missing": 1, "filtered": 1, "rejected": 1, "wrong": 1}
        )

    def test_compare_predictions_counts_both_directions(self):
        from run import transitions

        rows = [dialogue("100", target="100"), dialogue("Нет"), dialogue("25", target="25")]
        self.assertEqual(transitions(rows, ["NONE", "NONE", "25"], ["100", "300", "25"]), (1, 1))

    def test_calibration_tie_and_fixed_config(self):
        from run import decoder

        chats = [dialogue("За 35", target="35"), dialogue("8 штук")]
        groups = [candidates(c) for c in chats]
        self.assertEqual(calibrate(chats, groups, [0.95, 0.05]), (0.50, "amount"))
        with self.assertRaises(ValueError):
            decoder("unknown")

    def test_same_price_in_training_and_prediction(self):
        for phrase, target in [
            ("Бюджет 230 000–200 000", "230 000"),
            ("Бюджет 20–10 тыс", "20"),
            ("От 3 млн до 3,5", "3,5"),
            ("Бюджет 8–12 тысяч", "12 тысяч"),
            ("Дам 1.500 млн или 2 млн", "2 млн"),
            ("За авто 3,4 млн и за комплект 3,5", "3,4 млн"),
            ("За 15к не возьму. Готов за 13к", "13к"),
            ("За 12 тыс — 500 за доставку", "12 тыс"),
            ("За 12 тыс — 500 скидка", "12 тыс"),
            ("За 12 тыс — 5 000 за доставку", "12 тыс"),
            ("Согласен на 12 тыс — 12 500 за доставку", "12 тыс"),
            ("За 500 — 1200 за доставку", "500"),
            ("Дам 1200 — 500 за доставку", "1200"),
            ("Предлагаю 1200, но 1500 не потяну", "1200"),
            ("Бюджет 50–10 тыс", "50"),
            ("Бюджет 5–10 тыс", "10 тыс"),
            ("За 12 тыс — 500 доплата", "12 тыс"),
            ("За 1,250 тыс или за 2 тыс", "2 тыс"),
            ("Сделаете скидку до 1200?", "1200"),
            ("За 7 тыс. Доставка 300–500 рублей", "7 тыс"),
        ]:
            with self.subTest(phrase=phrase):
                group = candidates(dialogue(phrase, target=target))
                self.assertIn(target, [c.text for c in group])
                self.assertEqual(predict([group], [0.99] * len(group), 0.3, "amount"), [target])

    def test_extra_ranges(self):
        for phrase in (
            "Доставка 500–700",
            "Скидка от 500 до 700",
            "До 300 руб. за доставку",
            "500–700 за доставку",
            "Дам 500–700 за доставку",
            "Бюджет 500 – 700 за доставку",
        ):
            group = candidates(dialogue(phrase))
            for strategy in ("amount", "score"):
                with self.subTest(phrase=phrase):
                    self.assertEqual(predict([group], [0.99] * len(group), 0.3, strategy), ["NONE"])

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
