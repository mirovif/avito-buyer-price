"""One low-LR continuation and a fixed two-snapshot probability average."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

import experiment_context as context
from experiment_kaggle import metrics,summary
from models import predict,split_train
from prices import candidates
from run import paired_interval,transitions
from solution import clean_train,read_chats
from stability import folds


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    args.data = args.data.resolve()
    parent = Path(".cache/context/ruroberta-context")/f"fold{args.fold}-seed42"
    source = json.loads((parent/"report.json").read_text(encoding="utf-8"))
    cfg = source["config"]
    checkpoint_path = parent/"best.pt"
    base_class = context.ContextModel

    class WarmModel(base_class):
        def __init__(self,encoder,pooling="last4"):
            super().__init__(encoder,pooling)
            checkpoint = torch.load(checkpoint_path,map_location="cpu",weights_only=True)
            self.load_state_dict(checkpoint["model"])

    context.ContextModel = WarmModel
    run_args = SimpleNamespace(data=args.data,name="ruroberta-low-lr",model=cfg["model"],revision=cfg["revision"],
                               pooling=cfg["pooling"],length=cfg["length"],batch=cfg["batch"],epochs=1,
                               lr=5e-6,seed=42,fold=args.fold,device="cuda",balanced=False,
                               parent_checkpoint_sha256=sha(checkpoint_path),wrapper_sha256=sha(__file__))
    try:
        context.run(run_args)
    finally:
        context.ContextModel = base_class
    folder = Path(".cache/context/ruroberta-low-lr")/f"fold{args.fold}-seed42"
    val = read_chats(args.data,"val")
    if args.fold:
        _,dev,val = list(folds(read_chats(args.data,"train"),val))[args.fold-1]
        old = np.load(f".cache/fold{args.fold}.npz")
        base = (old["boost"]+old["bert"])/2
    else:
        _,dev = split_train(clean_train(read_chats(args.data,"train"),val))
        base = (np.load(".cache/review-boost.npz")["s"]+np.load(".cache/review-bert.npz")["s"])/2
    dg,vg = [list(map(candidates,rows)) for rows in (dev,val)]
    n = sum(map(len,dg))
    original = np.load(parent/"scores.npz")
    warm = np.load(folder/"scores.npz")
    ids = [c.chat_id for c in dev+val]
    assert original["ids"].tolist()==warm["ids"].tolist()==ids
    variants = {"primary":original["scores"],"low_lr":warm["scores"],
                "snapshot_mean":(original["scores"]+warm["scores"])/2}
    options = []
    for name,p in variants.items():
        selected = context.settings(dev,dg,p[:n],base[:n])
        options.append({"method":name,**selected})
    selected = max(options,key=lambda row:(row["dev_macro"],row["method"]=="primary"))
    p = variants[selected["method"]]
    blended = (1-selected["weight"])*base+selected["weight"]*p
    before = predict(vg,(1-source["selection"]["weight"])*base[n:]+source["selection"]["weight"]*original["scores"][n:],
                     source["selection"]["threshold"],"context")
    after = predict(vg,blended[n:],selected["threshold"],"context")
    result = {"selection":selected,"options":options,"primary":summary("PRIMARY",val,before),
              "refined":summary("DEV-SELECTED REFINEMENT",val,after),
              "fixed_broken":transitions(val,before,after),"delta_ci95":paired_interval(val,after,before).tolist(),
              "code_sha256":sha(__file__),"note":"Continuation begins at the fit-only selected checkpoint; val never trains the model."}
    result["fold"] = args.fold
    (folder/"refinement-selection.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    np.savez(folder/"refinement-scores.npz",scores=blended,ids=ids)
    if not args.fold:
        Path(".cache/refinement-selection.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--fold",type=int,choices=[0,1,2,3],default=0)
    run(parser.parse_args())
