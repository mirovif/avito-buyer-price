"""Small, cross-fitted probability calibration; selection never uses test labels."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression

from experiment_context import settings
from experiment_kaggle import metrics,refined_text,summary
from models import CATEGORIES,predict,split_train
from prices import candidates
from run import flatten,paired_interval,transitions
from solution import clean_train,read_chats
from stability import bucket,folds


def design(items,scores,method):
    z = logit(np.clip(scores,1e-6,1-1e-6))[:,None]
    if method=="category":
        z = np.column_stack([z]+[np.array([c.chat.vertical==name for c in items],dtype=float) for name in CATEGORIES])
    return z


def weights(items,method):
    if method!="category":
        return np.ones(len(items))
    counts = {name:sum(c.chat.vertical==name for c in items) for name in CATEGORIES}
    return np.array([min(4.,(max(counts.values())/counts[c.chat.vertical])**.5) for c in items])


def fit_calibrator(items,scores,labels,method):
    model = LogisticRegression(C=.1,max_iter=500,random_state=42)
    model.fit(design(items,scores,method),labels,sample_weight=weights(items,method))
    return {"method":method,"coef":model.coef_[0].tolist(),"intercept":float(model.intercept_[0]),
            "categories":list(CATEGORIES),"C":.1}


def apply_calibrator(items,scores,calibrator):
    if calibrator is None:
        return np.asarray(scores)
    if calibrator["categories"]!=list(CATEGORIES):
        raise ValueError("Category order differs from calibration fit")
    x = design(items,scores,calibrator["method"])
    return expit(x@np.array(calibrator["coef"])+calibrator["intercept"])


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
    source = json.loads((folder/"report.json").read_text(encoding="utf-8"))
    cache = np.load(folder/"scores.npz")
    assert cache["ids"].tolist()==[c.chat_id for c in dev+test]
    neural = cache["scores"]
    dg,tg = [list(map(candidates,rows)) for rows in (dev,test)]
    items = flatten(dg)
    n = len(items)
    assert len(neural)==len(base)==n+sum(map(len,tg))
    labels = np.array([c.text==c.chat.target or refined_text(c)==c.chat.target for c in items],dtype=int)
    owners = np.array([i for i,g in enumerate(dg) for _ in g])
    buckets = np.array([bucket(c,"probability-calibration",3) for c in dev])
    selected = source["selection"]
    current = (1-selected["weight"])*base+selected["weight"]*neural
    current_dev = metrics(dev,predict(dg,current[:n],selected["threshold"],"context"))["macro"]
    best = (current_dev,1,"primary",selected)
    options,oof_scores = [],{}
    for method in ("global","category"):
        oof = np.zeros(n)
        for fold in range(3):
            fit = np.flatnonzero(buckets[owners]!=fold)
            hold = np.flatnonzero(buckets[owners]==fold)
            model = fit_calibrator([items[i] for i in fit],neural[fit],labels[fit],method)
            oof[hold] = apply_calibrator([items[i] for i in hold],neural[hold],model)
        choice = settings(dev,dg,oof,base[:n])
        options.append({"method":method,**choice})
        oof_scores[method] = oof
        key = (choice["dev_macro"],0,method,choice)
        if key[:2]>best[:2]:
            best = key
        print(json.dumps(options[-1]),flush=True)
    method,choice = best[2],best[3]
    calibrator = None
    calibrated = neural.copy()
    if method!="primary":
        calibrator = fit_calibrator(items,neural[:n],labels,method)
        calibrated = np.concatenate([oof_scores[method],apply_calibrator(flatten(tg),neural[n:],calibrator)])
    mixed = (1-choice["weight"])*base+choice["weight"]*calibrated
    before = predict(tg,current[n:],selected["threshold"],"context")
    after = predict(tg,mixed[n:],choice["threshold"],"context")
    result = {"name":args.name,"fold":args.fold,"selected_method":method,"selection":choice,
              "calibrator":calibrator,"options":options,"primary_dev":current_dev,
              "primary":summary("PRIMARY",test,before),"calibrated":summary("CALIBRATED",test,after),
              "fixed_broken":transitions(test,before,after),"delta_ci95":paired_interval(test,after,before).tolist(),
              "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (folder/"calibration-report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    np.savez(folder/"calibration-scores.npz",scores=mixed,ids=[c.chat_id for c in dev+test])
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--name",default="ruroberta-context")
    parser.add_argument("--fold",type=int,choices=[0,1,2,3],default=0)
    run(parser.parse_args())
