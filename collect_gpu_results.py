"""Package aggregate experiment metrics, without conversations or predictions."""

import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def collect(folder=Path(".cache"), output=Path("gpu-results.zip")):
    paths = sorted(folder.glob("kaggle-neural-*-base-cuda.json"))
    if not paths:
        raise ValueError("No completed GPU experiments found")
    mixture = folder / "kaggle-mixtures.json"
    if mixture.exists():
        paths.append(mixture)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for path in paths:
            value = json.loads(path.read_text(encoding="utf-8"))
            archive.writestr(path.name,json.dumps(value,ensure_ascii=False,indent=2))
    print(output, "|", len(paths), "aggregate reports")


if __name__ == "__main__":
    collect()
