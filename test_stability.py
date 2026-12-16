import unittest
from dataclasses import replace

from stability import folds
from test_solution import dialogue


class StabilityTest(unittest.TestCase):
    def test_clean_and_split(self):
        rows = [replace(dialogue(f"За {i}"), chat_id=str(i)) for i in range(300)]
        duplicate = replace(rows[1], chat_id="duplicate")
        conflicting = replace(rows[2], chat_id="conflict", target="2")
        val = [replace(rows[0], chat_id="holdout")]
        parts = list(folds(rows + [duplicate, conflicting], val))
        self.assertEqual(len(parts), 3)
        expected = {c.chat_id for c in rows} - {"0", "2"}
        seen = []
        for train, dev, test in parts:
            self.assertTrue(train and dev and test)
            self.assertCountEqual([c.chat_id for c in train + dev + test], expected)
            seen.extend(c.chat_id for c in test)
        self.assertCountEqual(seen, expected)

    def test_duplicate_id_with_different_messages(self):
        with self.assertRaises(ValueError):
            list(folds([dialogue("За 10"), dialogue("За 20")], []))
