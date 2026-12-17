import unittest

from models import predict
from prices import Chat, Message, candidates
from service_context import adjust_services


class ServiceContextTest(unittest.TestCase):
    def test_promotions_never_turn_measures_or_delivery_budget_into_price(self):
        for text, scores, expected in [
            ("Потолок 3 м", [0.2], "NONE"),
            ("Бюджет 10к, но потолок 3м", [0.2, 0.2], "10к"),
            ("Бюджет на доставку до 1200", [0.2], "NONE"),
            ("Бюджет на ремонт до 1200", [0.2], "1200"),
            ("Не согласен на 2000/час", [0.8], "NONE"),
        ]:
            with self.subTest(text=text):
                chat = Chat("007", "Services", (Message(False, text),))
                self.assertEqual(predict([candidates(chat)], scores, 0.4, "context"), [expected])

    def test_history_does_not_suppress_conditional_purchase(self):
        chat = Chat("007", "Services", (Message(False, "Купил бы за 18000"),))
        self.assertEqual(predict([candidates(chat)], [0.85], 0.4, "context"), ["18000"])

    def test_acceptance_beats_earlier_rejection(self):
        for text, expected in [
            ("Кто согласится за 8000 сделать? Думаю, за 6000 это нормально", "6000"),
            ("Бюджет на потолок 15000", "15000"),
            ("Итого потолок 15000, плюс подключение электрики", "NONE"),
            ("По цене планирую 6000. За 8000 слишком дорого", "6000"),
        ]:
            with self.subTest(text=text):
                chat = Chat("007", "Services", (Message(False, text),))
                group = candidates(chat)
                self.assertEqual(predict([group], [0.26] * len(group), 0.4, "context"), [expected])

    def check_offer(self, texts, scores, target):
        chat = Chat("007", "Services", tuple(Message(i % 2 == 1, s) for i, s in enumerate(texts)))
        group = candidates(chat)
        answer = predict([group], scores, 0.4, "amount")[0]
        self.assertEqual(adjust_services(chat, group, scores, answer), target)

    def test_explicit_intent(self):
        for phrase, target in [
            ("Бюджет на услугу до: 1 800", "1 800"),
            ("Думали в 20 тыс уложиться", "20 тыс"),
            ("На 850 не сойдёмся?", "850"),
            ("Рассчитывала на 3 тыс", "3 тыс"),
            ("Сможете приехать за 2500?", "2500"),
            ("Хочу собрать компьютер за 60 к", "60 к"),
            ("Цена нужна в районе 2500 р", "2500 р"),
            ("Могу предложить 1,2к", "1,2к"),
            # Восстановление префикса «тысяч» выполняется отдельно, в span_refine.
            ("Хотелось бы в тысяч 8 уложиться", "8"),
            ("В районе 12 часов", "NONE"),
            ("В 12 дней уложиться", "NONE"),
            ("Не больше 500мл", "NONE"),
            ("Потолок 3 м", "NONE"),
            ("Цена на 5 человек", "NONE"),
            ("Не согласен на 4000", "NONE"),
            ("Хотим уложиться в 2 недели", "NONE"),
            ("Скидку 500 рублей?", "NONE"),
            ("Стоимость 2600 руб", "2600 руб"),
            ("Хотя бы за 4000?", "4000"),
            ("12 тысяч на руки", "12 тысяч"),
            ("За 1200 хотел бы", "1200"),
        ]:
            with self.subTest(phrase=phrase):
                self.check_offer([phrase], [0.2], target)

    def test_buyer_answers_budget_question(self):
        self.check_offer(["Добрый день", "На какой бюджет рассчитываете?", "1 200"], [0.25], "1 200")
        self.check_offer(["Здравствуйте", "Сколько метров?", "100"], [0.25], "NONE")
        self.check_offer(["Здравствуйте", "Какой бюджет?", "Брал за 9000"], [0.7], "NONE")
        self.check_offer(["Привет", "Какой ценник крайний?", "На 4500"], [0.27], "4500")
        self.check_offer(["Добрый день", "Какую сумму скидки хотите?", "500"], [0.26], "NONE")
        self.check_offer(["Бюджет 2000, в районе 3000 у других"], [0.88, 0.1], "2000")

    def test_previous_price_and_rejection(self):
        self.check_offer(["Брал за 18000. За 10000 сделаете?"], [0.7, 0.8], "10000")
        self.check_offer(["Купил за 18000"], [0.8], "NONE")
        self.check_offer(["Продал за 8000"], [0.8], "NONE")
        self.check_offer(["1500 дорого. Согласен на 1200"], [0.6, 0.21], "1200")
        self.check_offer(["Вам 1500 подходит?", "Да", "Могу и 1700"], [0.7, 0.6], "1700")
        self.check_offer(["За 1200?", "За 1300", "1300 стоит?"], [0.7, 0.55], "1200")
        self.check_offer(["Ремонт", "За 1300", "1300?"], [0.6], "NONE")
        self.check_offer(["Ремонт", "За 1300", "1300 меня устраивает"], [0.6], "1300")
        self.check_offer(["Будет 1000 верно?"], [0.54], "NONE")
        self.check_offer(["Не согласен на 4000"], [0.76], "NONE")
        self.check_offer(["За 1200 не сойдёмся. Могу за 900"], [0.65, 0.63], "900")
        self.check_offer(["За 1200 не сойдёмся?"], [0.2], "1200")
        self.check_offer(["Могу предложить 200р. Или 200 руб"], [0.12, 0.63], "200 руб")
        self.check_offer(["8000 дороговато, но давайте"], [0.68], "8000")
        self.check_offer(["За 1200?", "За 1300", "Сойдёмся за 1300?"], [0.7, 0.19], "1300")
        self.check_offer(["Что по срокам?", "Сегодня"], [], "NONE")
