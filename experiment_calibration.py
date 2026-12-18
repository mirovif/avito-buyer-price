"""Inner-dev-only global/category threshold ablation with untouched outer tests."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_kaggle import summary
from models import CATEGORIES, predict, split_train
from prices import candidates
from run import macro, paired_interval
from solution import clean_train, evaluate, read_chats
from stability import folds


def calibrate(chats,groups,scores):
    grid = [.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7]
    stats = {t:evaluate(chats,predict(groups,scores,t,"context")) for t in grid}
    common = max(grid,key=lambda t:(macro(stats[t]),-abs(t-.4)))
    own = {v:max(grid,key=lambda t:(stats[t][v].f1,-abs(t-common))) for v in CATEGORIES}
    return {"global":{v:common for v in CATEGORIES},"category":own,
            "shrunk":{v:(own[v]+common)/2 for v in CATEGORIES}}


def decode(chats,groups,scores,thresholds):
    offset,answers = 0,[]
    for chat,g in zip(chats,groups):
        answers.extend(predict([g],scores[offset:offset+len(g)],thresholds[chat.vertical],"context"))
        offset += len(g)
    if offset != len(scores):
        raise ValueError("Candidate cache mismatch")
    return answers


def run(data):
    train,val = read_chats(data,"train"),read_chats(data,"val")
    splits = list(folds(train,val))
    fit,dev = split_train(clean_train(train,val))
    splits.append((fit,dev,val))
    result,pooled,merged,base_all = [],{},[],[]
    for i,(_,dev,test) in enumerate(splits,1):
        dg,tg = list(map(candidates,dev)),list(map(candidates,test))
        n = sum(map(len,dg))
        if i<=3:
            cache = np.load(f".cache/fold{i}.npz")
            scores = (cache["boost"]+cache["bert"])/2
        else:
            scores = (np.load(".cache/review-boost.npz")["s"]+
                      np.load(".cache/review-bert.npz")["s"])/2
        base = predict(tg,scores[n:],.4,"context")
        record = {"fold":i,"baseline":summary(f"FOLD{i} baseline",test,base),"variants":{}}
        for name,thresholds in calibrate(dev,dg,scores[:n]).items():
            answers = decode(test,tg,scores[n:],thresholds)
            record["variants"][name] = summary(name+str(thresholds),test,answers)
            record["variants"][name]["thresholds"] = thresholds
            if i<=3:
                pooled.setdefault(name,[]).extend(answers)
        if i<=3:
            merged.extend(test)
            base_all.extend(base)
        result.append(record)
    total = {"folds":result,"pooled":{"baseline":summary("OOF baseline",merged,base_all)}}
    for name,answers in pooled.items():
        total["pooled"][name] = summary("OOF "+name,merged,answers)
        total["pooled"][name]["delta_ci95"] = paired_interval(merged,answers,base_all).tolist()
    Path(".cache/kaggle-calibration.json").write_text(json.dumps(total,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    run(parser.parse_args().data)
