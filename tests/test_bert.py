"""Проверка токенизации и градиентного шага без интернета и переписок."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from prices import candidates
from tests.test_solution import dialogue


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "Установлен только LightGBM")
class BertTest(unittest.TestCase):
    def test_local_bert_training_and_prediction(self):
        from transformers import BertConfig, BertModel, BertTokenizerFast

        from tinybert import score_bert

        with tempfile.TemporaryDirectory() as folder:
            vocab = Path(folder) / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nза\nштук\n", encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            tokenizer.save_pretrained(folder)
            model = BertModel(
                BertConfig(
                    vocab_size=len(tokenizer),
                    hidden_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    intermediate_size=32,
                    max_position_embeddings=80,
                )
            )
            model.save_pretrained(folder)
            train = candidates(dialogue("За 120?", target="120")) + candidates(dialogue("Нужно 5 штук"))
            test = candidates(dialogue("За 150 возьму", "Дорого", "Тогда 180"))
            with patch("tinybert.MODEL", folder):
                scores = score_bert(train, test)
            self.assertEqual(len(scores), 2)
            self.assertTrue(np.all((scores >= 0) & (scores <= 1)))
