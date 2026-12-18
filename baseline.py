"""Recompute the original full-train baseline for test, in an isolated cache."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from models import predict
from prices import candidates
from run import flatten
from solution import clean_train,read_chats,write_answer
from tabular import score_boost
from tinybert import score_bert


def run(args):
    test = read_chats(args.data,"test")
    train = clean_train(read_chats(args.data,"train")+read_chats(args.data,"val"),test)
    fg,tg = [list(map(candidates,rows)) for rows in (train,test)]
    source_hash = hashlib.sha256(args.data.read_bytes()).hexdigest()
    folder = Path(".cache/final-ruroberta")
    folder.mkdir(parents=True,exist_ok=True)
    cache_path = folder/"baseline-test.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        assert z["ids"].tolist()==[c.chat_id for c in test] and z["data_sha256"].item()==source_hash
        boost,bert = z["boost"],z["bert"]
    else:
        print(f"Full baseline: train={len(train)}, test={len(test)}",flush=True)
        x,y = flatten(fg),flatten(tg)
        boost = score_boost(x,y)
        bert = score_bert(x,y)
        np.savez(cache_path,boost=boost,bert=bert,ids=[c.chat_id for c in test],data_sha256=source_hash)
    answers = predict(tg,(boost+bert)/2,.4,"context")
    output = Path("answer_baseline_retrained.csv")
    write_answer(output,test,answers)
    report = {"train_chats":len(train),"test_chats":len(test),"data_sha256":source_hash,
              "output":str(output),"output_sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
              "price_count":len(answers)-answers.count("NONE")}
    (folder/"baseline-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    run(parser.parse_args())
