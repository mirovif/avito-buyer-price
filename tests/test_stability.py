import unittest
from dataclasses import replace

from experiments.stability import folds
from tests.test_solution import dialogue


class StabilityTest(unittest.TestCase):
    def test_fixed_thresholds_match_prediction(self):
        from prices import candidates
        from experiments.stability import fixed_predictions

        groups = [candidates(dialogue("За 35")), candidates(dialogue("Дам 40"))]
        self.assertEqual(fixed_predictions("blend", groups, [0.35, 0.40]), ["NONE", "40"])
        self.assertEqual(fixed_predictions("boost", groups, [0.35, 0.40]), ["35", "40"])

    def test_blend_uses_scores_from_same_fold(self):
        from unittest.mock import patch

        import numpy as np

        from experiments.stability import fold_scores

        calls = []

        def fake(name):
            def score(train, items):
                calls.append(name)
                return np.full(len(items), {"linear": 0.1, "boost": 0.25, "bert": 0.75}[name])

            return score

        with patch("experiments.stability.select", side_effect=fake):
            scores = fold_scores([], [1, 2], with_bert=True)
        self.assertCountEqual(calls, ["linear", "boost", "bert"])
        np.testing.assert_allclose(scores["blend"], [0.5, 0.5])
        np.testing.assert_allclose(scores["light"], [0.175, 0.175])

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
