"""Cross-fitted inner-dev stacking using a new encoder, with explicit NONE."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from experiment_kaggle import decode_meta,features,meta_predict,metrics,summary
from models import predict,split_train
from prices import candidates
from run import paired_interval,transitions
from solution import clean_train,read_chats
from stability import bucket,folds


def rich_features(groups,boost,bert,neural):
    rows,labels,sizes = features(groups,boost,bert)
    offset,row_offset = 0,0
    for group in groups:
        if not group:
            continue
        p = np.asarray(neural[offset:offset+len(group)])
        offset += len(group)
        values = np.array([c.value for c in group])
        common = {"neural_max":float(p.max()),"neural_mean":float(p.mean()),
                  "neural_second":float(np.sort(p)[-2]) if len(p)>1 else 0.,
                  "neural_count40":int((p>=.4).sum())}
        for i,c in enumerate(group):
            other = np.delete(p,i)
            row = rows[row_offset+i]
            row.update(common)
            row.update(neural=float(p[i]),neural_logit=float(np.log(np.clip(p[i],1e-6,1-1e-6)/(1-np.clip(p[i],1e-6,1-1e-6)))),
                       neural_margin=float(p[i]-max(other,default=0)),
                       neural_minus_boost=float(p[i]-row["boost"]),
                       neural_minus_tiny=float(p[i]-row["bert"]),
                       neural_higher_confident=int(((values>c.value)&(p>=.4)).sum()))
        rows[row_offset+len(group)].update(common|{"neural":0.,"neural_logit":0.,"neural_margin":0.})
        row_offset += len(group)+1
    if offset!=len(neural):
        raise ValueError("Neural cache length differs")
    return rows,labels,sizes


def row_indices(groups):
    result,offset = [],0
    for group in groups:
        length = len(group)+1 if group else 0
        result.append(np.arange(offset,offset+length))
        offset += length
    return result


def subset(data,groups,indices):
    rows,labels,sizes = data
    positions = row_indices(groups)
    selected = np.concatenate([positions[i] for i in indices]).astype(int)
    return ([rows[i] for i in selected],labels[selected],
            [len(groups[i])+1 for i in indices if groups[i]]),selected


def run(args):
    train,val = read_chats(args.data,"train"),read_chats(args.data,"val")
    if args.fold:
        _,dev,test = list(folds(train,val))[args.fold-1]
        old = np.load(f".cache/fold{args.fold}.npz")
        boost,bert = old["boost"],old["bert"]
    else:
        _,dev = split_train(clean_train(train,val))
        test = val
        boost = np.load(".cache/review-boost.npz")["s"]
        bert = np.load(".cache/review-bert.npz")["s"]
    folder = Path(".cache/context")/args.name/f"fold{args.fold}-seed42"
    source = json.loads((folder/"report.json").read_text(encoding="utf-8"))
    cache = np.load(folder/"scores.npz")
    assert cache["ids"].tolist()==[c.chat_id for c in dev+test]
    neural = cache["scores"]
    dg,tg = [list(map(candidates,rows)) for rows in (dev,test)]
    n = sum(map(len,dg))
    assert len(neural)==len(boost)==len(bert)==n+sum(map(len,tg))
    a = rich_features(dg,boost[:n],bert[:n],neural[:n])
    b = rich_features(tg,boost[n:],bert[n:],neural[n:])
    selection = source["selection"]
    base = (boost+bert)/2
    current = (1-selection["weight"])*base+selection["weight"]*neural
    current_dev = predict(dg,current[:n],selection["threshold"],"context")
    current_test = predict(tg,current[n:],selection["threshold"],"context")
    best = (metrics(dev,current_dev)["macro"],1,"current","current",.4)
    records = []
    predictions = {}
    for objective in ("binary","lambdarank"):
        oof = np.zeros(len(a[0]))
        for fold in range(3):
            fit_indices = [i for i,c in enumerate(dev) if bucket(c,"meta",3)!=fold]
            hold_indices = [i for i,c in enumerate(dev) if bucket(c,"meta",3)==fold]
            fit_data,_ = subset(a,dg,fit_indices)
            hold_data,positions = subset(a,dg,hold_indices)
            scores,_ = meta_predict(fit_data,hold_data,objective,rounds=120)
            oof[positions] = scores
        predictions[objective] = oof
        for mode in ("direct","context"):
            thresholds = (.4,) if mode=="direct" else (.25,.35,.4,.5,.6)
            for threshold in thresholds:
                score = metrics(dev,decode_meta(dg,oof,mode,threshold))["macro"]
                records.append({"objective":objective,"mode":mode,"threshold":threshold,"dev_oof":score})
                key = (score,0,objective,mode,threshold)
                if key[:2]>best[:2]:
                    best = key
        print(objective,json.dumps([r for r in records if r["objective"]==objective]),flush=True)
    if best[2]=="current":
        answers = current_test
    else:
        scores,_ = meta_predict(a,b,best[2],rounds=120)
        answers = decode_meta(tg,scores,best[3],best[4])
        np.savez(folder/"meta-scores.npz",scores=scores,ids=[c.chat_id for c in test])
    baseline = predict(tg,base[n:],.4,"context")
    result = {"name":args.name,"fold":args.fold,"selected":{"dev_oof":best[0],"objective":best[2],"mode":best[3],"threshold":best[4]},
              "options":records,"primary":summary("PRIMARY MODEL",test,current_test),
              "meta":summary("CROSSFIT-SELECTED META",test,answers),
              "baseline":summary("BASELINE",test,baseline),"fixed_broken":transitions(test,current_test,answers),
              "delta_primary_ci95":paired_interval(test,answers,current_test).tolist(),
              "delta_baseline_ci95":paired_interval(test,answers,baseline).tolist(),
              "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (folder/"meta-report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    (folder/"meta-source.py").write_bytes(Path(__file__).read_bytes())
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--name",default="ruroberta-context")
    parser.add_argument("--fold",type=int,choices=[0,1,2,3],default=0)
    run(parser.parse_args())
