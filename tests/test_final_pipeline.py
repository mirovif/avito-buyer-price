"""Offline integration checks for the exact training and export entry points."""

import csv
import hashlib
import json
import os
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from transformers import BertConfig, BertModel, BertTokenizerFast

import predict
import training
from solution import read_chats, write_answer
from tests.test_cli import row, write_csv


def task_zip(folder):
    write_csv(folder, "train", [row("train", "Goods", "За 100", "100")])
    write_csv(folder, "val", [row("val", "Goods", "Бюджет 120", "120")])
    write_csv(folder, "test", [row("007", "Goods", "За 150")])
    archive = folder / "task.zip"
    with ZipFile(archive, "w") as stream:
        for split in ("train", "val", "test"):
            stream.write(folder / f"{split}.csv", f"{split}.csv")
    return archive


class FinalPipelineTest(unittest.TestCase):
    def test_selected_training_cached_export_and_recipe_guard(self):
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary):
            root = Path.cwd().resolve()
            data = task_zip(root)
            model_path = root / "tiny-model"
            model_path.mkdir()
            vocab = model_path / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nза\n100\n120\n150\n", encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            tokenizer.save_pretrained(model_path)
            BertModel(BertConfig(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                                 num_hidden_layers=2, num_attention_heads=2,
                                 max_position_embeddings=64)).save_pretrained(model_path)
            recipe = {"config": {"model": str(model_path), "revision": "local-fixture",
                                  "pooling": "last4", "length": 40, "batch": 2,
                                  "lr": 2e-5, "seed": 42},
                      "selected_epoch": 1, "selection": {"weight": .5, "threshold": .4}}
            recipe_path = root / "recipe.json"
            recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
            cache = root / ".cache/final-ruroberta"
            cache.mkdir(parents=True)
            np.savez(cache / "baseline-test.npz", ids=["007"], boost=[.9], bert=[.9],
                     data_sha256=hashlib.sha256(data.read_bytes()).hexdigest())
            args = SimpleNamespace(data=data, output=root / "answer.csv", device="cpu")
            with patch("training.RECIPE_PATH", recipe_path), patch("builtins.print"):
                training.run(args)
                first = args.output.read_bytes()
                self.assertEqual(list(csv.reader(first.decode().splitlines())),
                                 [["chat_id", "target_price"], ["007", "150"]])
                self.assertTrue((cache / "model.pt").is_file())
                self.assertEqual(json.loads((cache / "final-history.json").read_text())[0]["epoch"], 1)
                with patch("training.AutoModel.from_pretrained", side_effect=AssertionError("Cached export must not retrain")):
                    training.run(args)
                self.assertEqual(args.output.read_bytes(), first)
                recipe["selection"]["threshold"] = .5
                recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "different configuration"):
                    training.run(args)
                self.assertEqual(args.output.read_bytes(), first)

    def test_single_command_preserves_external_paths_and_validates_export(self):
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary), patch.dict(os.environ):
            # Windows runners may expose TEMP through its 8.3 alias.
            # Compare canonical paths, as the CLI does before changing cwd.
            root = Path.cwd().resolve()
            task_zip(root)
            calls = []

            def baseline(args):
                self.assertEqual(args.data, root / "task.zip")
                calls.append("baseline")

            def context(args):
                self.assertEqual(args.output, root / "result.csv")
                calls.append("context")
                write_answer(args.output, read_chats(args.data, "test"), ["150"])

            with patch("baseline.run", side_effect=baseline), patch("training.run", side_effect=context):
                predict.run(SimpleNamespace(data=Path("task.zip"), output=Path("result.csv"),
                                            device="cpu", offline=True))
            self.assertEqual(calls, ["baseline", "context"])
            self.assertEqual(Path.cwd().resolve(), root)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual((root / "result.csv").read_text(encoding="utf-8"),
                             "chat_id,target_price\n007,150\n")

    def test_single_command_rejects_input_overwrite_before_loading_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary) / "task.zip"
            data.write_bytes(b"original input")
            with self.assertRaisesRegex(ValueError, "replace the input"):
                predict.run(SimpleNamespace(data=data, output=data, device="cpu", offline=True))
            self.assertEqual(data.read_bytes(), b"original input")


if __name__ == "__main__":
    unittest.main()
