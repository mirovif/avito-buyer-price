import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from prices import Chat, Message
from prepare_validation_baselines import prepare


class ValidationBaselinesTest(unittest.TestCase):
    def test_clean_split_order_and_cache_provenance(self):
        train = [Chat(str(i), "Goods", (Message(False, f"За 100 заберу {'а' * (i+1)}"),), "100")
                 for i in range(30)]
        val = [Chat("val", "Goods", (Message(False, "Бюджет 300"),), "300")]
        train += [Chat("duplicate", "Goods", val[0].messages, "300")]
        calls = []

        def score(fit, items):
            calls.append(([c.chat.chat_id for c in fit], [c.chat.chat_id for c in items]))
            self.assertNotIn("duplicate", calls[-1][0])
            self.assertNotIn("val", calls[-1][0])
            self.assertTrue(set(calls[-1][0]).isdisjoint(calls[-1][1]))
            return np.full(len(items), .7)

        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary:
            try:
                os.chdir(temporary)
                data = Path("task.zip")
                data.write_bytes(b"synthetic input signature")
                with patch("prepare_validation_baselines.read_chats", side_effect=lambda _, split: train if split == "train" else val), \
                     patch("prepare_validation_baselines.score_boost", side_effect=score), \
                     patch("prepare_validation_baselines.score_bert", side_effect=score):
                    prepare(data)
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(calls[0], calls[1])
                    with np.load(".cache/review-boost.npz") as cache:
                        self.assertEqual(cache["ids"][-1], "val")
                    prepare(data)
                    self.assertEqual(len(calls), 2)
                    data.write_bytes(b"different dataset")
                    with self.assertRaisesRegex(ValueError, "cache mismatch"):
                        prepare(data)
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
