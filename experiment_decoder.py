"""Dev-only selection of semantic decoding versus production price rules."""

import argparse
import json
from pathlib import Path
import numpy as np

from experiment_context import THRESHOLDS,WEIGHTS
from experiment_kaggle import metrics,summary
from models import predict,split_train
from prices import candidates
from run import paired_interval,transitions
from solution import clean_train,read_chats
from span_refine import refine_span


def decode(groups,scores,threshold,mode):
    if mode=="context":
        return predict(groups,scores,threshold,"context")
    answers = predict(groups,scores,threshold,mode,filter_fees=mode!="score",infer_scale=True)
    result,offset = [],0
    for group,answer in zip(groups,answers):
        p = scores[offset:offset+len(group)]
        offset += len(group)
        result.append(refine_span(group[0].chat,group,p,answer) if group else "NONE")
    return result


def run(args):
    val = read_chats(args.data,"val")
    _,dev = split_train(clean_train(read_chats(args.data,"train"),val))
    dg,vg = [list(map(candidates,rows)) for rows in (dev,val)]
    n = sum(map(len,dg))
    ids = [c.chat_id for c in dev+val]
    base = (np.load(".cache/review-boost.npz")["s"]+np.load(".cache/review-bert.npz")["s"])/2
    base_answers = predict(vg,base[n:],.4,"context")
    paths = sorted(Path(".cache/context").glob("*/fold0-seed42/scores.npz"))
    paths += sorted(Path(".cache/token").glob("*/fold0-seed42/scores.npz"))
    paths += sorted(Path(".cache/qa").glob("*/fold0-seed42/scores.npz"))
    if args.names:
        paths = [p for p in paths if p.parent.parent.name in args.names]
    records = {}
    for path in paths:
        cache = np.load(path)
        assert cache["ids"].tolist()==ids and len(cache["scores"])==len(base)
        scores = cache["scores"]
        best = None
        for mode in ("context","amount","score"):
            for weight in WEIGHTS:
                z = (1-weight)*base[:n]+weight*scores[:n]
                for threshold in THRESHOLDS:
                    score = metrics(dev,decode(dg,z,threshold,mode))["macro"]
                    key = (score,mode=="context",-weight,-abs(threshold-.4))
                    if best is None or key>best[0]:
                        best = (key,mode,weight,threshold)
        key,mode,weight,threshold = best
        z = (1-weight)*base[n:]+weight*scores[n:]
        answers = decode(vg,z,threshold,mode)
        name = path.parent.parent.name
        records[name] = {"mode":mode,"weight":weight,"threshold":threshold,"dev_macro":key[0],
                         "val":summary(name+f" {mode} weight={weight} t={threshold}",val,answers),
                         "fixed_broken":transitions(val,base_answers,answers),
                         "delta_ci95":paired_interval(val,answers,base_answers).tolist()}
        args.output.write_text(json.dumps(records,indent=2),encoding="utf-8")
        print(json.dumps({name:records[name]}),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--names",nargs="*")
    parser.add_argument("--output",type=Path,default=Path(".cache/decoder-ablation.json"))
    run(parser.parse_args())
