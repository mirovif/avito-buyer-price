"""Cross-fitted, shrunk category mixture weights; the threshold stays fixed."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from experiment_context import WEIGHTS
from experiment_kaggle import metrics,summary
from models import CATEGORIES,predict,split_train
from prices import candidates
from run import paired_interval,transitions
from solution import clean_train,evaluate,read_chats
from stability import bucket,folds


def learn_weights(chats,groups,base,neural,anchor,threshold,strength):
    offsets = np.cumsum([0]+[len(g) for g in groups])
    result = {}
    for category in CATEGORIES:
        rows = [i for i,c in enumerate(chats) if c.vertical==category]
        if not rows:
            result[category] = anchor
            continue
        indices = np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in rows]).astype(int)
        cs,gs = [chats[i] for i in rows],[groups[i] for i in rows]
        best = max(WEIGHTS,key=lambda w:(evaluate(cs,predict(gs,(1-w)*base[indices]+w*neural[indices],threshold,"context"))[category].f1,-abs(w-anchor)))
        positive = sum(c.target!="NONE" for c in cs)
        alpha = positive/max(1,positive+strength)
        result[category] = anchor+alpha*(best-anchor)
    return result


def mixture(groups,base,neural,weights):
    by_row = np.array([weights[c.chat.vertical] for g in groups for c in g])
    if len(by_row)!=len(base) or len(base)!=len(neural):
        raise ValueError("Candidate mixture length differs")
    return (1-by_row)*base+by_row*neural


def subset(chats,groups,base,neural,indices):
    offsets = np.cumsum([0]+[len(g) for g in groups])
    rows = np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in indices]).astype(int)
    return [chats[i] for i in indices],[groups[i] for i in indices],base[rows],neural[rows],rows


def run(args):
    train,val = read_chats(args.data,"train"),read_chats(args.data,"val")
    if args.fold:
        _,dev,test = list(folds(train,val))[args.fold-1]
        old = np.load(f".cache/fold{args.fold}.npz")
        base = (old["boost"]+old["bert"])/2
    else:
        _,dev = split_train(clean_train(train,val))
        test = val
        base = (np.load(".cache/review-boost.npz")["s"]+np.load(".cache/review-bert.npz")["s"])/2
    folder = Path(".cache/context")/args.name/f"fold{args.fold}-seed42"
    report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
    cache = np.load(folder/"scores.npz")
    assert cache["ids"].tolist()==[c.chat_id for c in dev+test]
    neural = cache["scores"]
    dg,tg = [list(map(candidates,rows)) for rows in (dev,test)]
    n = sum(map(len,dg))
    anchor,threshold = report["selection"]["weight"],report["selection"]["threshold"]
    primary = (1-anchor)*base+anchor*neural
    primary_dev = metrics(dev,predict(dg,primary[:n],threshold,"context"))["macro"]
    best = (primary_dev,1,None)
    options = []
    for strength in (0.,100.):
        oof = np.zeros(n)
        for fold in range(3):
            fit_indices = [i for i,c in enumerate(dev) if bucket(c,"category-weight",3)!=fold]
            hold_indices = [i for i,c in enumerate(dev) if bucket(c,"category-weight",3)==fold]
            cs,gs,b,p,_ = subset(dev,dg,base[:n],neural[:n],fit_indices)
            learned = learn_weights(cs,gs,b,p,anchor,threshold,strength)
            _,held,b,p,positions = subset(dev,dg,base[:n],neural[:n],hold_indices)
            oof[positions] = mixture(held,b,p,learned)
        score = metrics(dev,predict(dg,oof,threshold,"context"))["macro"]
        options.append({"strength":strength,"dev_oof":score})
        if (score,0)>best[:2]:
            best = (score,0,strength)
        print(json.dumps(options[-1]),flush=True)
    learned = {name:anchor for name in CATEGORIES}
    if best[2] is not None:
        learned = learn_weights(dev,dg,base[:n],neural[:n],anchor,threshold,best[2])
    blended = mixture(dg+tg,base,neural,learned)
    before = predict(tg,primary[n:],threshold,"context")
    after = predict(tg,blended[n:],threshold,"context")
    result = {"name":args.name,"fold":args.fold,"selected_strength":best[2],"weights":learned,
              "threshold":threshold,"dev_oof":best[0],"primary_dev":primary_dev,"options":options,
              "primary":summary("PRIMARY",test,before),"weighted":summary("CATEGORY WEIGHTS",test,after),
              "fixed_broken":transitions(test,before,after),"delta_ci95":paired_interval(test,after,before).tolist(),
              "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (folder/"weight-refinement.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    np.savez(folder/"weight-refinement-scores.npz",scores=blended,ids=[c.chat_id for c in dev+test])
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--name",default="ruroberta-context")
    parser.add_argument("--fold",type=int,choices=[0,1,2,3],default=0)
    run(parser.parse_args())
