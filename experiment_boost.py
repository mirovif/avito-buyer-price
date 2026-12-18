"""Full-fit candidate competition/semantic features and noise-aware boosting.

No neural in-sample predictions are fed to the model. The same outer splits as
the production model are used; decoder/threshold are selected on inner dev.
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import CountVectorizer

from experiment_kaggle import decode_meta, features, summary
from experiment_neural import select_settings, supervision
from intent import ACTION, COMPARISON, DENIED, FUNDS, NOT_OFFER, PAST, has_funds, request
from models import predict, split_train
from prices import candidates, can_promote, rule_score
from run import flatten
from solution import clean_train, read_chats
from stability import folds
from tabular import keywords


def design(groups):
    rules = [rule_score(c) for c in flatten(groups)]
    rows, labels, sizes = features(groups,rules,rules)
    texts, offset = [], 0
    weights = []
    for group in groups:
        if not group:
            continue
        for c in group:
            left,right = c.left.lower()[-65:],c.right.lower()[:65]
            rows[offset] |= {
                "can_promote": can_promote(c), "request": request(left,right),
                "has_funds": has_funds(left,right), "funds": bool(FUNDS.search(left)),
                "past": bool(PAST.search(left)), "denied": bool(DENIED.search(right)),
                "not_offer": bool(NOT_OFFER.search(left)),
                "action_right": bool(ACTION.search(right)),
                "comparison_left": bool(COMPARISON.search(left)),
            }
            offset += 1
            texts.append(keywords(c))
        texts.append("nullalternative")
        offset += 1
        _,w = supervision(group,True)
        weights.extend(w)
        weights.append(1.)
    return rows,labels,sizes,texts,np.array(weights)


def run(data):
    train,val = read_chats(data,"train"),read_chats(data,"val")
    splits = list(folds(train,val))
    fit,dev = split_train(clean_train(train,val))
    splits.append((fit,dev,val))
    all_results = []
    for fold,(fit,dev,test) in enumerate(splits,1):
        print(f"FULL-FIT fold={fold} fit={len(fit)} dev={len(dev)} test={len(test)}",flush=True)
        fg,dg,tg = [list(map(candidates,rows)) for rows in (fit,dev,test)]
        a = design(fg)
        b = design(dg+tg)
        vectorizer = DictVectorizer(dtype=np.float32)
        counts = CountVectorizer(binary=True,min_df=15,dtype=np.float32)
        x = hstack([vectorizer.fit_transform(a[0]),counts.fit_transform(a[3])],format="csr")
        y = hstack([vectorizer.transform(b[0]),counts.transform(b[3])],format="csr")
        if fold <= 3:
            cache = np.load(f".cache/fold{fold}.npz")
            boost,bert = cache["boost"],cache["bert"]
        else:
            boost = np.load(".cache/review-boost.npz")["s"]
            bert = np.load(".cache/review-bert.npz")["s"]
        n = sum(map(len,dg))
        base = predict(tg,(boost[n:]+bert[n:])/2,.4,"context")
        record = {"fold":fold,"baseline":summary("REFINED",test,base),"variants":{}}
        for objective in ("binary","lambdarank"):
            for denoise in (False,True):
                if objective == "lambdarank" and denoise:
                    continue
                params = {"objective":objective,"learning_rate":.04,"num_leaves":15,
                          "min_data_in_leaf":20,"lambda_l2":5,"feature_fraction":.85,
                          "seed":42,"num_threads":4,"deterministic":True,
                          "force_col_wise":True,"verbosity":-1}
                if objective == "lambdarank":
                    params.update(lambdarank_truncation_level=3,label_gain=[0,1])
                ds = lgb.Dataset(x,label=a[1],group=a[2] if objective == "lambdarank" else None,
                                 weight=a[4] if denoise else None)
                model = lgb.train(params,ds,num_boost_round=260)
                raw = model.predict(y,raw_score=True,num_threads=4)
                # Direct candidate-vs-NONE competition.
                out = decode_meta(dg+tg,raw,"direct")
                name = objective+("_denoise" if denoise else "")
                record["variants"][name+"_direct"] = summary(name+" direct",test,out[len(dev):])
                # Convert to candidate scores to retain established semantic decoder.
                scores,offset = [],0
                for group in dg+tg:
                    if group:
                        z = raw[offset:offset+len(group)+1]
                        offset += len(group)+1
                        scores.extend(1/(1+np.exp(-np.clip(z[:-1]-z[-1],-30,30))))
                scores = np.asarray(scores)
                settings = select_settings(dev,dg,scores[:n])
                out = predict(tg,scores[n:],*settings)
                record["variants"][name] = summary(name+f" selected={settings}",test,out)
                record["variants"][name]["settings"] = settings
                # Blend this additional model into the established ensemble.
                mixed = (boost+bert+scores)/3
                out = predict(tg,mixed[n:],.4,"context")
                record["variants"][name+"_threeway"] = summary(name+" threeway",test,out)
        all_results.append(record)
        Path(".cache/kaggle-boost.json").write_text(json.dumps(all_results,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    run(parser.parse_args().data)
