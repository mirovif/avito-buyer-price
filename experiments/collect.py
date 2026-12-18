"""Pool genuinely held-out predictions of the three outer train partitions."""

import argparse
import json
from pathlib import Path
import numpy as np
from experiments.metrics import summary
from models import predict
from prices import candidates
from run import paired_interval,transitions
from solution import read_chats
from experiments.stability import folds


def run(args):
    root = Path(".cache")/args.kind/args.name
    chats,baseline_answers,model_answers,details = [],[],[],[]
    for fold,(_,dev,test) in enumerate(folds(read_chats(args.data,"train"),read_chats(args.data,"val")),1):
        folder = root/f"fold{fold}-seed42"
        report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
        scores = np.load(folder/"scores.npz")
        assert scores["ids"].tolist()==[c.chat_id for c in dev+test]
        dg,tg = [list(map(candidates,rows)) for rows in (dev,test)]
        n = sum(map(len,dg))
        cache = np.load(f".cache/fold{fold}.npz")
        base = (cache["boost"]+cache["bert"])/2
        assert len(base)==len(scores["scores"])
        selection = report["selection"]
        blended = (1-selection["weight"])*base[n:]+selection["weight"]*scores["scores"][n:]
        baseline_answers.extend(predict(tg,base[n:],.4,"context"))
        model_answers.extend(predict(tg,blended,selection["threshold"],"context"))
        chats.extend(test)
        details.append({"fold":fold,"selection":selection,"epoch":report["selected_epoch"],
                        "baseline":report["baseline"],"blend":report["blend"]})
    result = {"name":args.name,"folds":details,
              "baseline":summary("POOLED OUTER BASELINE",chats,baseline_answers),
              "model":summary("POOLED OUTER MODEL",chats,model_answers),
              "fixed_broken":transitions(chats,baseline_answers,model_answers),
              "delta_ci95":paired_interval(chats,model_answers,baseline_answers).tolist(),
              "caveat":"Architecture selected after earlier retrospective analyses; not a new untouched test."}
    (root/"outer-summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--name",required=True)
    parser.add_argument("--kind",choices=["context"],default="context")
    run(parser.parse_args())
