"""Score extra colloquial candidates with a frozen selected encoder on CPU."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer

from candidate_extensions import extended_candidates
from experiment_context import ContextModel,encode_candidates,infer
from experiment_kaggle import metrics,summary
from models import predict,split_train
from prices import candidates
from run import flatten,paired_interval,transitions
from solution import clean_train,read_chats


def key(c):
    return c.index,c.start,c.end


def merge_scores(original,extended,scores,extra_scores,scale):
    result,old_offset,extra_offset = [],0,0
    for old,new in zip(original,extended):
        old_map = {key(c):scores[old_offset+j] for j,c in enumerate(old)}
        old_offset += len(old)
        for c in new:
            if key(c) in old_map:
                result.append(old_map[key(c)])
            else:
                result.append(extra_scores[extra_offset]*scale)
                extra_offset += 1
    assert old_offset==len(scores) and extra_offset==len(extra_scores)
    return np.array(result)


def run(args):
    torch.set_num_threads(3)
    val = read_chats(args.data,"val")
    _,dev = split_train(clean_train(read_chats(args.data,"train"),val))
    original = list(map(candidates,dev+val))
    extended = list(map(extended_candidates,dev+val))
    extras = [[c for c in new if key(c) not in {key(x) for x in old}]
              for old,new in zip(original,extended)]
    print("Extra candidates",len(flatten(extras)),flush=True)
    folder = Path(".cache/context")/args.name/"fold0-seed42"
    report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
    config = report["config"]
    tokenizer = AutoTokenizer.from_pretrained(config["model"],revision=config["revision"])
    model = ContextModel(AutoModel.from_pretrained(config["model"],revision=config["revision"]),config["pooling"])
    checkpoint = torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(checkpoint.pop("model"))
    inference_args = SimpleNamespace(device="cpu",batch=8)
    extra_scores = infer(model,tokenizer,encode_candidates(tokenizer,extras,config["length"]),inference_args)
    baseline = (np.load(".cache/review-boost.npz")["s"]+np.load(".cache/review-bert.npz")["s"])/2
    cache = np.load(folder/"scores.npz")
    assert cache["ids"].tolist()==[c.chat_id for c in dev+val]
    neural = cache["scores"]
    selection = report["selection"]
    old_scores = (1-selection["weight"])*baseline+selection["weight"]*neural
    n = sum(map(len,original[:len(dev)]))
    new_n = sum(map(len,extended[:len(dev)]))
    base_dev = predict(original[:len(dev)],old_scores[:n],selection["threshold"],"context")
    best = (metrics(dev,base_dev)["macro"],0.)
    records = []
    for scale in (.25,.5,.75,1.):
        joined = merge_scores(original,extended,old_scores,extra_scores,scale)
        answers = predict(extended[:len(dev)],joined[:new_n],selection["threshold"],"context")
        score = metrics(dev,answers)["macro"]
        records.append({"scale":scale,"dev_macro":score})
        if (score,-scale)>(best[0],-best[1]):
            best = (score,scale)
    before = predict(original[len(dev):],old_scores[n:],selection["threshold"],"context")
    if best[1]:
        joined = merge_scores(original,extended,old_scores,extra_scores,best[1])
        after = predict(extended[len(dev):],joined[new_n:],selection["threshold"],"context")
    else:
        after = before
    result = {"name":args.name,"extra_candidates":len(extra_scores),"scale":best[1],"dev_macro":best[0],
              "dev_options":records,"original_model":summary("ORIGINAL MODEL",val,before),
              "extended_model":summary("EXTRA CANDIDATES",val,after),
              "fixed_broken":transitions(val,before,after),"delta_ci95":paired_interval(val,after,before).tolist(),
              "note":"Only extra candidates use CPU FP32; original predictions remain cached CUDA BF16."}
    (folder/"candidate-extension.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--name",default="mdeberta-context")
    run(parser.parse_args())
