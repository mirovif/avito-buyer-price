"""Checks for candidate retention, label independence and the new GPU model."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from experiment_context import ContextModel, batch_tensors, encode_candidates
from prices import candidates
from test_solution import dialogue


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

    def test_dense_windows_cover_long_dialogue_and_mask_seller(self):
        from experiment_token import encode_windows
        chat = dialogue("За 120", "150 "*80, "привет "*150+"За 150", target="150")
        encoded = encode_windows(self.tokenizer, [candidates(chat)], 40)
        other = encode_windows(self.tokenizer, [candidates(replace(chat,target="NONE"))], 40)
        windows, references, count = encoded
        self.assertEqual(count, 2)
        self.assertEqual({j for _,j,_,_ in references}, {0,1})
        self.assertEqual(references, other[1])
        for row, alternative in zip(windows, other[0]):
            self.assertEqual(row[0], alternative[0])
            self.assertTrue((row[1] == alternative[1]).all())
            self.assertLessEqual(len(row[0]), 40)
            self.assertTrue(((row[2].sum(-1)>0) <= (row[1]>0)).all())
        self.assertTrue(any(row[2].sum() for row in windows))

    def test_dense_three_channel_loss_backpropagates(self):
        from experiment_token import TokenModel, batch, encode_windows
        windows = encode_windows(self.tokenizer, [candidates(dialogue("За 120",target="120"))],40)[0]
        model = TokenModel(BertModel(BertConfig(vocab_size=len(self.tokenizer),hidden_size=16,
                                    intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,
                                    max_position_embeddings=64)))
        ids,mask,targets = batch(windows,[0],"cpu",0)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(ids,ids.ne(0)),targets,reduction="none")
        (loss*mask[:,:,None]).sum().backward()
        self.assertTrue(torch.isfinite(model.head.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
