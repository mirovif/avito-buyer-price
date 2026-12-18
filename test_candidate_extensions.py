import unittest
from dataclasses import replace
from candidate_extensions import extended_candidates
from prices import candidates
from test_solution import dialogue


class ExtensionsTest(unittest.TestCase):
    def test_colloquial_amounts_keep_source_spelling(self):
        chat = dialogue("Бюджет пару т, ну максимум мил 5",target="мил 5")
        values = {c.text:c.value for c in extended_candidates(chat)}
        self.assertEqual(values["пару т"],2000)
        self.assertEqual(values["мил 5"],1500000)
        self.assertTrue(all(c.text in chat.messages[c.index].text for c in extended_candidates(chat)))

    def test_labels_roles_hidden_markup_and_existing_candidates(self):
        chat = dialogue("За 120? <NAME-мил5>","пару т", "Рассчитывала на пару тысяч")
        first = extended_candidates(chat)
        second = extended_candidates(replace(chat,target="пару тысяч"))
        self.assertEqual([(c.index,c.start,c.end,c.value) for c in first],[(c.index,c.start,c.end,c.value) for c in second])
        self.assertTrue(all(c.index!=1 for c in first))
        self.assertTrue(set((c.index,c.start,c.end) for c in candidates(chat)) <= set((c.index,c.start,c.end) for c in first))
        self.assertFalse(any(c.text=="мил5" for c in first))

    def test_no_partial_unit_or_word_match(self):
        chat = dialogue("пару тарелок и миллиметр 5")
        self.assertEqual([(c.index,c.start,c.end) for c in extended_candidates(chat)],[(c.index,c.start,c.end) for c in candidates(chat)])


if __name__=="__main__":
    unittest.main()
