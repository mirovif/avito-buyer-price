"""Aggregate precision/recall diagnostics for frozen selected predictions."""

import argparse
import json
from pathlib import Path
import numpy as np
from models import CATEGORIES,predict,split_train
from prices import candidates
from solution import clean_train,evaluate,read_chats
from stability import folds


def record(chats,answers):
    stats = evaluate(chats,answers)
    result = {}
    for category in CATEGORIES:
        s = stats[category]
        result[category] = {"correct":s.correct,"predicted":s.predicted,"total":s.total,
                            "precision":s.correct/max(1,s.predicted),"recall":s.correct/max(1,s.total),"f1":s.f1}
    return {"macro_f1":sum(row["f1"] for row in result.values())/len(result),"categories":result}


def run(data):
    train,val = read_chats(data,"train"),read_chats(data,"val")
    _,dev = split_train(clean_train(train,val))
    groups = list(map(candidates,val))
    n = sum(len(candidates(c)) for c in dev)
    folder = Path(".cache/context/ruroberta-context")
    source = json.loads((folder/"fold0-seed42/report.json").read_text(encoding="utf-8"))
    scores = np.load(folder/"fold0-seed42/scores.npz")
    assert scores["ids"].tolist()==[c.chat_id for c in dev+val]
    base = (np.load(".cache/review-boost.npz")["s"][n:]+np.load(".cache/review-bert.npz")["s"][n:])/2
    choice = source["selection"]
    mixed = (1-choice["weight"])*base+choice["weight"]*scores["scores"][n:]
    result = {"val":{"baseline":record(val,predict(groups,base,.4,"context")),
                     "model":record(val,predict(groups,mixed,choice["threshold"],"context"))}}
    assert abs(result["val"]["model"]["macro_f1"]-source["blend"]["macro"])<1e-12
    chats,before,after = [],[],[]
    for fold,(_,dev,test) in enumerate(folds(train,val),1):
        source = json.loads((folder/f"fold{fold}-seed42/report.json").read_text(encoding="utf-8"))
        z = np.load(folder/f"fold{fold}-seed42/scores.npz")
        assert z["ids"].tolist()==[c.chat_id for c in dev+test]
        n = sum(len(candidates(c)) for c in dev)
        old = np.load(f".cache/fold{fold}.npz")
        base = (old["boost"][n:]+old["bert"][n:])/2
        choice = source["selection"]
        mixed = (1-choice["weight"])*base+choice["weight"]*z["scores"][n:]
        groups = list(map(candidates,test))
        chats.extend(test)
        before.extend(predict(groups,base,.4,"context"))
        after.extend(predict(groups,mixed,choice["threshold"],"context"))
    result["oof"] = {"baseline":record(chats,before),"model":record(chats,after)}
    outer = json.loads((folder/"outer-summary.json").read_text(encoding="utf-8"))
    assert abs(result["oof"]["model"]["macro_f1"]-outer["model"]["macro"])<1e-12
    Path(".cache/precision-recall-diagnostics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    run(parser.parse_args().data)
