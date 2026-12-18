"""Export aggregate architecture reports; never export chats, scores or weights."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile


def collect(root=Path(".cache"),output=Path("architecture-results.zip")):
    paths = []
    models = []
    allowed = {"report.json","config.json","history.json","outer-summary.json","candidate-extension.json","meta-report.json","calibration-report.json","refinement-selection.json","weight-refinement.json"}
    for kind in ("context","token","qa"):
        for path in sorted((root/kind).rglob("*.json")):
            if path.name in allowed:
                paths.append(path)
            if path.name=="report.json" and path.parent.name=="fold0-seed42":
                report = json.loads(path.read_text(encoding="utf-8"))
                models.append({"name":path.parent.parent.name,"kind":kind,
                               "selected_epoch":report["selected_epoch"],"dev":report["selection"]["dev_macro"],
                               "val_blend":report["blend"]["macro"],"val_standalone":report["standalone"]["macro"],
                               "delta_ci95":report["delta_ci95"]})
    paths += sorted(root.glob("decoder-*.json"))
    for name in ("architecture-ensemble.json","research-hardware.json","refinement-selection.json","precision-recall-diagnostics.json","final-output-verification.json"):
        if (root/name).exists():
            paths.append(root/name)
    for name in ("baseline-report.json","final-report.json","final-config.json","final-history.json"):
        path = root/"final-ruroberta"/name
        if path.exists():
            paths.append(path)
    if not models:
        raise ValueError("No completed architecture reports")
    summary = {"models":models,"best_variant_by_dev":max(models,key=lambda m:m["dev"])["name"],
               "warning":"Local retrospective evaluation; model selection and conditional intervals do not establish hidden-test quality."}
    with ZipFile(output,"w",compression=ZIP_DEFLATED) as archive:
        archive.writestr("summary.json",json.dumps(summary,ensure_ascii=False,indent=2))
        for path in paths:
            value = json.loads(path.read_text(encoding="utf-8"))
            archive.writestr(path.relative_to(root).as_posix(),json.dumps(value,ensure_ascii=False,indent=2))
        environment = root/"research-environment.txt"
        if environment.exists():
            archive.writestr("environment.txt",environment.read_text(encoding="utf-8-sig"))
        notes = Path("KAGGLE_RESEARCH_2026-12-17.md")
        if notes.exists():
            archive.writestr(notes.name,notes.read_text(encoding="utf-8"))
    print(output,len(paths),"aggregate JSON reports",flush=True)
    return summary


if __name__=="__main__":
    collect()
