import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from transformers import BertConfig,BertForQuestionAnswering,BertTokenizerFast
from experiment_qa import QASpanModel,batch,marginal_qa_loss,qa_windows
from prices import candidates
from test_solution import dialogue


class QATest(unittest.TestCase):
    def test_duplicate_answers_and_none_have_correct_marginal_loss(self):
        logits = torch.zeros(2,4,2,requires_grad=True)
        targets = torch.zeros(2,4,3)
        targets[0,1:3,1:] = 1.
        loss = marginal_qa_loss(logits,torch.ones(2,4),targets)
        self.assertAlmostEqual(loss.item(),(np.log(2)+np.log(4))/2,places=6)
        loss.backward()
        self.assertTrue((logits.grad[0,1:3]<0).all())
        self.assertTrue((logits.grad[1,0]<0).all())

    def test_qa_windows_do_not_use_answers_and_pretrained_head_trains(self):
        with tempfile.TemporaryDirectory() as folder:
            vocab = Path(folder)/"vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n120\nза\nпривет\n",encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            chat = dialogue("привет "*150+"За 120",target="120")
            encoded = qa_windows(tokenizer,[candidates(chat)],64)
            other = qa_windows(tokenizer,[candidates(replace(chat,target="NONE"))],64)
            self.assertEqual(encoded[1],other[1])
            for row,alternative in zip(encoded[0],other[0]):
                self.assertEqual(row[0],alternative[0])
                self.assertTrue((row[1]==alternative[1]).all())
                self.assertEqual(row[1][0],1.)
                self.assertLessEqual(len(row[0]),64)
            pretrained = BertForQuestionAnswering(BertConfig(vocab_size=len(tokenizer),hidden_size=16,
                            intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,max_position_embeddings=80))
            model = QASpanModel(pretrained)
            self.assertIs(model.head,pretrained.qa_outputs)
            ids,mask,targets = batch(encoded[0],[0],"cpu",0)
            loss = marginal_qa_loss(model(ids,ids.ne(0)),mask,targets)
            loss.backward()
            self.assertTrue(torch.isfinite(model.head.weight.grad).all())


if __name__=="__main__":
    unittest.main()
