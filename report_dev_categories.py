"""Aggregate category diagnostics on dev only."""
import json
from pathlib import Path
import numpy as np
from experiment_context import THRESHOLDS
from experiment_kaggle import metrics
from models import predict,split_train
from prices import candidates
from solution import clean_train,read_chats

data = Path("Данные_для_кандидатов.zip")
_,dev = split_train(clean_train(read_chats(data,"train"),read_chats(data,"val")))
groups = list(map(candidates,dev))
n = sum(map(len,groups))
base = (np.load(".cache/review-boost.npz")["s"][:n]+np.load(".cache/review-bert.npz")["s"][:n])/2
print(json.dumps({"baseline":metrics(dev,predict(groups,base,.4,"context"))}))
for path in sorted(Path(".cache/context").glob("*/fold0-seed42/report.json")):
    report = json.loads(path.read_text(encoding="utf-8"))
    z = np.load(path.with_name("scores.npz"))["scores"][:n]
    t = max(THRESHOLDS,key=lambda t:(metrics(dev,predict(groups,z,t,"context"))["macro"],-abs(t-.4)))
    print(json.dumps({"name":path.parent.parent.name,"threshold":t,
          "standalone_dev":metrics(dev,predict(groups,z,t,"context"))}))
