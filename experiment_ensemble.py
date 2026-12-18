"""Greedy complementary encoder blending; all choices use dev, never val."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_context import settings
from experiment_kaggle import summary
from models import predict, split_train
from prices import candidates
from run import paired_interval, transitions
from solution import clean_train, read_chats


def run(args):
    val = read_chats(args.data,"val")
    _,dev = split_train(clean_train(read_chats(args.data,"train"),val))
    dg,vg = [list(map(candidates,rows)) for rows in (dev,val)]
    ids = [c.chat_id for c in dev+val]
    n = sum(map(len,dg))
    base = (np.load(".cache/review-boost.npz")["s"]+np.load(".cache/review-bert.npz")["s"])/2
    models = {}
    paths = sorted(Path(".cache/context").glob("*/fold0-seed42/scores.npz"))
    paths += sorted(Path(".cache/token").glob("*/fold0-seed42/scores.npz"))
    paths += sorted(Path(".cache/qa").glob("*/fold0-seed42/scores.npz"))
    old_span = Path(".cache/kaggle-neural-span-fold0-epochs3-base-cuda.npz")
    if old_span.exists():
        paths.append(old_span)
    for path in paths:
        cache = np.load(path)
        assert cache["ids"].tolist()==ids and len(cache["scores"])==len(base)
        name = path.parent.parent.name if path.name=="scores.npz" else path.stem
        models[name] = cache["scores"]
    if not models:
        raise ValueError("No architecture predictions found")
    current,weights,history = base.copy(),{"baseline":1.},[]
    for stage in range(args.stages):
        options = []
        for name,scores in models.items():
            if weights.get(name,0.)>0.:
                continue
            selected = settings(dev,dg,scores[:n],current[:n])
            options.append((selected["dev_macro"],-selected["weight"],name,selected))
        if not options:
            break
        _,_,name,selected = max(options,key=lambda row:row[:3])
        weight = selected["weight"]
        current = (1-weight)*current+weight*models[name]
        weights = {k:v*(1-weight) for k,v in weights.items()}
        weights[name] = weights.get(name,0.)+weight
        history.append({"stage":stage+1,"added":name,**selected,"weights":weights.copy()})
        print(json.dumps(history[-1]),flush=True)
        if weight==0.:
            break
    answers = predict(vg,current[n:],selected["threshold"],"context")
    base_answers = predict(vg,base[n:],.4,"context")
    result = {"input_models":list(models),"history":history,"weights":weights,
              "threshold":selected["threshold"],"baseline":summary("BASELINE",val,base_answers),
              "ensemble":summary("DEV-SELECTED ARCHITECTURE ENSEMBLE",val,answers),
              "fixed_broken":transitions(val,base_answers,answers),
              "delta_ci95":paired_interval(val,answers,base_answers).tolist()}
    args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    np.savez(args.output.with_suffix(".npz"),scores=current,ids=ids)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--stages",type=int,default=2)
    parser.add_argument("--output",type=Path,default=Path(".cache/architecture-ensemble.json"))
    run(parser.parse_args())
