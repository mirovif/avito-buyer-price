"""Checks for leakage and the chat-level experimental objective."""

import unittest
import tempfile
import json
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from experiment_kaggle import decode_meta, features
from prices import candidates
from test_solution import dialogue


class ExperimentalMetaTest(unittest.TestCase):
    def test_result_archive_contains_only_aggregate_reports(self):
        from collect_gpu_results import collect

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            report = "kaggle-neural-span-fold0-epochs3-base-cuda.json"
            (root/report).write_text(json.dumps({"baseline":{"macro":.8}}),encoding="utf-8")
            (root/"conversations.csv").write_text("private",encoding="utf-8")
            output = root/"result.zip"
            collect(root,output)
            with ZipFile(output) as archive:
                self.assertEqual(archive.namelist(),[report])

    def test_features_do_not_depend_on_target(self):
        chat = dialogue("За 120?", "Дорого", "Тогда 180", target="180")
        a = candidates(chat)
        b = candidates(replace(chat, target="NONE"))
        first = features([a], np.array([.4,.7]), np.array([.5,.8]))
        second = features([b], np.array([.4,.7]), np.array([.5,.8]))
        self.assertEqual(first[0], second[0])
        self.assertFalse(np.array_equal(first[1],second[1]))

    def test_explicit_none_and_empty_group(self):
        group = candidates(dialogue("За 120?"))
        self.assertEqual(decode_meta([[],group], [.1,.9]), ["NONE","NONE"])
        self.assertEqual(decode_meta([group], [.9,.1]), ["120"])

    def test_cache_size_mismatch_is_rejected(self):
        group = candidates(dialogue("За 120?"))
        with self.assertRaises(ValueError):
            features([group], [.2,.3], [.2,.3])


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "Neural dependencies absent")
class ExperimentalWinnerTest(unittest.TestCase):
    def test_none_and_duplicate_occurrences_are_marginalized(self):
        import torch
        from experiment_neural import winner_loss

        positive = candidates(dialogue("За 120?", "Нет", "120", target="120"))
        z = torch.tensor([0.,0.],requires_grad=True)
        loss = winner_loss(z,[positive])
        self.assertAlmostEqual(loss.item(),np.log(3)-np.log(2),places=6)
        loss.backward()
        self.assertTrue(bool((z.grad<0).all()))
        negative = candidates(dialogue("Нужно 5 штук"))
        z = torch.tensor([0.],requires_grad=True)
        loss = winner_loss(z,[negative])
        self.assertAlmostEqual(loss.item(),np.log(2),places=6)
        loss.backward()
        self.assertGreater(z.grad.item(),0)

    def test_denoise_does_not_ignore_larger_competitor(self):
        from experiment_neural import supervision

        group = candidates(dialogue("За 100?", "Дорого", "Тогда 120 или 150",target="120"))
        labels, weights = supervision(group,True)
        self.assertEqual(labels.tolist(),[0.,1.,0.])
        self.assertEqual(weights.tolist(),[0.,1.,1.])


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "Neural dependencies absent")
class ExperimentalSpanTest(unittest.TestCase):
    @staticmethod
    def tokenizer(text, max_length, **kwargs):
        # Character tokenizer makes offsets/truncation entirely deterministic.
        n = min(len(text),max_length-2)
        return {"input_ids": [1]+[3]*n+[2],
                "offset_mapping": [(0,0)]+[(i,i+1) for i in range(n)]+[(0,0)]}

    def test_boundaries_and_encoding_are_label_independent(self):
        from experiment_span import encode_dialogue

        chat = dialogue("За 120?", "Дорого", "Тогда 180",target="180")
        encoded,spans = encode_dialogue(self.tokenizer,candidates(chat))
        other = encode_dialogue(self.tokenizer,candidates(replace(chat,target="NONE")))
        self.assertEqual((encoded,spans),other)
        self.assertEqual([b-a+1 for a,b in spans],[3,3])
        self.assertLess(spans[0][1],spans[1][0])

    def test_uncovered_boundary_abstains_instead_of_changing_window(self):
        from experiment_span import encode_dialogue

        group = candidates(dialogue("Здравствуйте! "*40+"За 120?",target="120"))
        _,spans = encode_dialogue(self.tokenizer,group,max_length=32)
        self.assertEqual(spans,[None])

    def test_both_neural_architectures_train_and_score_offline(self):
        from transformers import BertConfig, BertModel, BertTokenizerFast
        from experiment_neural import score_model
        from experiment_span import score_span

        with tempfile.TemporaryDirectory() as folder:
            vocab = Path(folder)/"vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nза\nштук\n",encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            tokenizer.save_pretrained(folder)
            model = BertModel(BertConfig(vocab_size=len(tokenizer),hidden_size=16,
                                         num_hidden_layers=1,num_attention_heads=2,
                                         intermediate_size=32,max_position_embeddings=80))
            model.save_pretrained(folder,safe_serialization=False)
            model.save_pretrained(folder,safe_serialization=True)
            train = [candidates(dialogue("За 120?",target="120")),
                     candidates(dialogue("Нужно 5 штук"))]
            test = [[],candidates(dialogue("За 150 возьму"))]
            with patch("experiment_neural.MODEL",folder),patch("experiment_neural.DEVICE","cpu"):
                scores = score_model(train,test,"winner",epochs=1)
            self.assertEqual(len(scores),1)
            self.assertTrue(np.all((scores>=0)&(scores<=1)))
            with patch("experiment_span.MODEL",folder):
                scores = score_span(train,test,epochs=1,device="cpu")
            self.assertEqual(len(scores),1)
            self.assertTrue(np.all((scores>=0)&(scores<=1)))


if __name__ == "__main__":
    unittest.main()
