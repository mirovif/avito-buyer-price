import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def row(chat_id, vertical, text, target=None):
    value = {
        "chat_id": chat_id,
        "vertical": vertical,
        "payload": json.dumps([{"side": False, "text": text}], ensure_ascii=False),
    }
    if target is not None:
        value["target"] = target
    return value


def write_csv(path, name, rows):
    fields = ["chat_id", "vertical", "payload"] + ([] if name == "test" else ["target"])
    with path.joinpath(name + ".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class CliSmokeTest(unittest.TestCase):
    def test_test_set_without_numbers_needs_no_models(self):
        import run

        write_csv(self.path, "test", [row("000", "Goods", "Можно дешевле?")])
        output = self.path / "answer.csv"
        with patch("run.select", side_effect=AssertionError("Нет фрагментов для оценки")):
            run.submit(self.path, "blend", output)
        self.assertEqual(output.read_text(encoding="utf-8"), "chat_id,target_price\n000,NONE\n")

    def test_default_submission_uses_both_models(self):
        import numpy as np

        import run

        def fake(name):
            return lambda train, test: np.full(len(test), 0.1 if name == "boost" else 0.9)

        output = self.path / "blend.csv"
        with (
            patch("run.select", side_effect=fake) as models,
            patch("builtins.print"),
            patch.object(sys, "argv", ["run.py", "predict", str(self.archive), "--output", str(output)]),
        ):
            run.main()
        self.assertEqual([call.args[0] for call in models.call_args_list], ["boost", "bert"])
        with output.open(encoding="utf-8", newline="") as stream:
            self.assertEqual(next(csv.DictReader(stream))["target_price"], "200")

    def test_default_submission_recovers_a_budget_in_context(self):
        import numpy as np

        import run

        write_csv(
            self.path,
            "test",
            [
                row("001", "Services", "За 6500 делал, а сейчас бюджет 4000 рублей"),
                row("007", "Realty", "В 45 тысяч уложимся?"),
            ],
        )
        output = self.path / "offers.csv"
        with (
            patch("run.select", return_value=lambda train, test: np.array([0.02, 0.1, 0.23])),
            patch.object(sys, "argv", ["run.py", "predict", str(self.path), "--output", str(output)]),
            patch("builtins.print"),
        ):
            run.main()
        self.assertEqual(
            output.read_text(encoding="utf-8"), "chat_id,target_price\n001,4000 рублей\n007,45 тысяч\n"
        )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        verticals = ["Goods", "Transport", "Realty", "Services"]
        train = []
        for n in range(96):
            vertical = verticals[n % 4]
            if n % 2:
                train.append(row(f"tr{n:03d}", vertical, f"За {100 + n} заберу", str(100 + n)))
            else:
                train.append(row(f"tr{n:03d}", vertical, f"Нужно {10 + n} штук", "NONE"))
        val = [
            row("va000", "Goods", "За 150 заберу", "150"),
            row("va001", "Transport", "Нужно 151 штук", "NONE"),
            row("va002", "Realty", "За 152 заберу", "152"),
            row("va003", "Services", "Нужно 153 штук", "NONE"),
        ]
        test = [
            row("007", "Goods", "За 200 заберу"),
            row("008", "Transport", "Нужно 201 штук"),
            row("009", "Realty", "За 202 заберу"),
            row("010", "Services", "Привет"),
        ]
        for name, rows in (("train", train), ("val", val), ("test", test)):
            write_csv(self.path, name, rows)
        self.archive = self.path / "data.zip"
        with zipfile.ZipFile(self.archive, "w") as archive:
            for name in ("train", "val", "test"):
                archive.write(self.path / (name + ".csv"), name + ".csv")

    def tearDown(self):
        self.temp.cleanup()

    def run_cli(self, command, *args, output=None, encoding="cp1251"):
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = encoding
        cmd = [sys.executable, str(ROOT / "run.py"), command, str(self.archive), *args]
        if output is not None:
            cmd += ["--output", str(output)]
        return subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment, check=False
        )

    def test_evaluate_and_predict_are_redirect_safe_and_preserve_contract(self):
        evaluated = self.run_cli("evaluate", "--model", "boost")
        self.assertEqual(evaluated.returncode, 0, evaluated.stdout.decode("utf-8", errors="replace"))
        self.assertIn("Обучение", evaluated.stdout.decode("utf-8"))
        self.assertIn(b"macro-F1", evaluated.stdout)

        output = self.path / "ответ.csv"
        predicted = self.run_cli("predict", "--model", "boost", output=output, encoding="cp1252")
        self.assertEqual(predicted.returncode, 0, predicted.stdout.decode("utf-8", errors="replace"))
        self.assertIn("ответ.csv", predicted.stdout.decode("utf-8"))
        with output.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["chat_id"] for row in rows], ["007", "008", "009", "010"])
        self.assertEqual(list(rows[0]), ["chat_id", "target_price"])
        self.assertEqual([row["target_price"] for row in rows], ["200", "NONE", "202", "NONE"])
        for item, text in zip(rows, ["За 200 заберу", "Нужно 201 штук", "За 202 заберу", "Привет"]):
            self.assertTrue(item["target_price"] == "NONE" or item["target_price"] in text)

    def test_predict_does_not_destroy_input_archive(self):
        before = self.archive.read_bytes()
        result = self.run_cli("predict", "--model", "boost", output=self.archive)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.archive.read_bytes(), before)
        with zipfile.ZipFile(self.archive) as archive:
            self.assertEqual(set(archive.namelist()), {"train.csv", "val.csv", "test.csv"})


if __name__ == "__main__":
    unittest.main()
