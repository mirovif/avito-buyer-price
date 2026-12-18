"""Checks for candidate retention, label independence and the new GPU model."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from context_model import ContextModel, batch_tensors, encode_candidates
from prices import candidates
from tests.test_solution import dialogue


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        vocab = Path(self.folder.name)/"vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nза\n120\n150\nпривет\n", encoding="utf-8")
        self.tokenizer = BertTokenizerFast(vocab_file=str(vocab))

    def tearDown(self):
        self.folder.cleanup()

    def test_long_dialogue_retains_late_candidate_and_ignores_target(self):
        chat = dialogue("привет "*400, "Нет", "За 120", target="120")
        rows = encode_candidates(self.tokenizer, [candidates(chat)], 40)
        self.assertEqual(rows, encode_candidates(self.tokenizer, [candidates(replace(chat, target="NONE"))], 40))
        ids, marker, (start, end) = rows[0]
        self.assertLessEqual(len(ids), 40)
        self.assertEqual(ids[marker], self.tokenizer.mask_token_id)
        self.assertEqual(ids[start:end], self.tokenizer.encode("120", add_special_tokens=False))

    def test_multiple_candidates_stay_distinct_with_correct_order(self):
        group = candidates(dialogue("За 120 или 150"))
        rows = encode_candidates(self.tokenizer, [[], group], 40)
        self.assertEqual(len(rows), 2)
        for row, candidate in zip(rows, group):
            ids, _, (start, end) = row
            self.assertEqual(ids[start:end], self.tokenizer.encode(candidate.text, add_special_tokens=False))

    def test_head_trains_and_padding_does_not_change_prediction(self):
        rows = encode_candidates(self.tokenizer, [candidates(dialogue("За 120")), candidates(dialogue("привет "*15+"За 150"))], 40)
        encoder = BertModel(BertConfig(vocab_size=len(self.tokenizer), hidden_size=16,
                                      intermediate_size=32, num_hidden_layers=2,
                                      num_attention_heads=2, max_position_embeddings=64))
        model = ContextModel(encoder)
        logits = model(*batch_tensors(rows, [0,1], "cpu", 0))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([1.,0.]))
        loss.backward()
        self.assertTrue(torch.isfinite(model.output.weight.grad).all())
        self.assertIsNotNone(encoder.embeddings.word_embeddings.weight.grad)
        model.eval()
        with torch.no_grad():
            a = model(*batch_tensors(rows, [0], "cpu", 0))[0]
            b = model(*batch_tensors(rows, [0,1], "cpu", 0))[0]
        self.assertAlmostEqual(a.item(), b.item(), places=5)




if __name__ == "__main__":
    unittest.main()
