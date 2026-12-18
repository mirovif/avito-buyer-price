"""Choose an additional model's weight/threshold on dev, including weight zero."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_kaggle import metrics, summary
from models import predict, split_train
from prices import candidates
from run import paired_interval, transitions
from solution import clean_train, read_chats


def run(data):
    val = read_chats(data,"val")
    _,dev = split_train(clean_train(read_chats(data,"train"),val))
    dg,vg = list(map(candidates,dev)),list(map(candidates,val))
    n = sum(map(len,dg))
    base = (np.load(".cache/review-boost.npz")["s"]+
            np.load(".cache/review-bert.npz")["s"])/2
    baseline = predict(vg,base[n:],.4,"context")
    result = {"baseline":summary("REFINED",val,baseline),"variants":{}}
    for path in sorted(Path(".cache").glob("kaggle-neural-*-fold0-*.npz")):
        z = np.load(path)
        assert z["ids"].tolist() == [c.chat_id for c in dev+val]
        other = z["scores"]
        if len(other) != len(base):
            raise ValueError("Candidate cache mismatch")
        best = None
        for weight in (0.,.1,.2,.35,.5,.75,1.):
            scores = (1-weight)*base+weight*other
            for threshold in (.25,.35,.4,.5,.6):
                answers = predict(dg,scores[:n],threshold,"context")
                score = metrics(dev,answers)["macro"]
                key = (score,-weight,-abs(threshold-.4))
                if best is None or key > best[0]:
                    best = (key,weight,threshold)
        key,weight,threshold = best
        scores = (1-weight)*base+weight*other
        answers = predict(vg,scores[n:],threshold,"context")
        name = path.stem
        record = summary(f"{name} weight={weight} threshold={threshold} dev={key[0]:.5f}",val,answers)
        record.update(weight=weight,threshold=threshold,dev_macro=key[0],
                      fixed_broken=transitions(val,baseline,answers),
                      delta_ci95=paired_interval(val,answers,baseline).tolist())
        result["variants"][name] = record
        Path(".cache/kaggle-mixtures.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    run(parser.parse_args().data)
