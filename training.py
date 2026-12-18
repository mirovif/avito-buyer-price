"""Train the selected contextual encoder on train+val and write a separate CSV.

Epochs, mixture weight and decoder threshold come from the dev-selected recipe.
Test targets never enter training, checkpoint selection or a reported metric.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import numpy as np
import torch
from torch import nn
from transformers import AutoModel,AutoTokenizer,get_linear_schedule_with_warmup

from context_model import ContextModel,batch_tensors,encode_candidates,infer,parameter_groups
from models import predict
from prices import candidates
from run import flatten
from solution import clean_train,read_chats,write_answer
from training_state import load_progress,save_progress

SOURCE_ROOT = Path(__file__).resolve().parent
RECIPE_PATH = SOURCE_ROOT/"configs"/"final-recipe.json"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    if not args.data.is_file():
        raise ValueError("Expected the original data ZIP")
    if args.output.resolve()==args.data.resolve():
        raise ValueError("Output must not replace the input ZIP")
    folder = Path(".cache/final-ruroberta")
    folder.mkdir(parents=True,exist_ok=True)
    source_path = RECIPE_PATH
    source = json.loads(source_path.read_text(encoding="utf-8"))
    recipe = source["config"]
    epochs = source["selected_epoch"]
    selection = source["selection"]
    config = {"data_sha256":sha(args.data),"model":recipe["model"],"revision":recipe["revision"],
              "pooling":recipe["pooling"],"length":recipe["length"],"batch":recipe["batch"],
              "lr":recipe["lr"],"seed":recipe["seed"],"epochs":epochs,
              "weight":selection["weight"],"threshold":selection["threshold"],
              "device":args.device,"recipe_sha256":sha(source_path),
              "code_sha256":{name:sha(SOURCE_ROOT/name) for name in (
                  "training.py","training_state.py","context_model.py","prices.py","models.py","solution.py")}}
    config_path = folder/"final-config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8"))!=config:
        raise ValueError("Final cache belongs to a different configuration")
    config_path.write_text(json.dumps(config,indent=2),encoding="utf-8")
    for name in config["code_sha256"]:
        (folder/name).write_bytes((SOURCE_ROOT/name).read_bytes())
    test = read_chats(args.data,"test")
    train = clean_train(read_chats(args.data,"train")+read_chats(args.data,"val"),test)
    fg,tg = [list(map(candidates,rows)) for rows in (train,test)]
    baseline_path = folder/"baseline-test.npz"
    if not baseline_path.exists():
        raise ValueError("Run predict.py to prepare the baseline first")
    baseline = np.load(baseline_path)
    ids = [c.chat_id for c in test]
    assert baseline["ids"].tolist()==ids and baseline["data_sha256"].item()==config["data_sha256"]
    base = (baseline["boost"]+baseline["bert"])/2
    score_path = folder/"context-test.npz"
    model_path = folder/"model.pt"
    if score_path.exists():
        cached = np.load(score_path)
        assert cached["ids"].tolist()==ids and cached["data_sha256"].item()==config["data_sha256"]
        scores = cached["scores"]
    else:
        torch.manual_seed(config["seed"])
        np.random.seed(config["seed"])
        torch.set_num_threads(6)
        tokenizer = AutoTokenizer.from_pretrained(config["model"],revision=config["revision"])
        model = ContextModel(AutoModel.from_pretrained(config["model"],revision=config["revision"]),config["pooling"]).to(args.device)
        if model_path.exists():
            saved = torch.load(model_path,map_location=args.device,weights_only=True)
            assert saved["config"]==config and saved["epochs"]==epochs
            model.load_state_dict(saved["model"])
            del saved
        else:
            print(f"FINAL train={len(train)} test={len(test)} epochs={epochs}",flush=True)
            training = encode_candidates(tokenizer,fg,config["length"])
            targets = torch.tensor([c.text==c.chat.target for c in flatten(fg)],dtype=torch.float,device=args.device)
            order = np.argsort([len(row[0]) for row in training],kind="stable")
            packs = [order[i:i+config["batch"]] for i in range(0,len(order),config["batch"])]
            optimizer = torch.optim.AdamW(parameter_groups(model,config["lr"]))
            scheduler = get_linear_schedule_with_warmup(optimizer,max(1,int(.1*len(packs)*epochs)),len(packs)*epochs)
            elapsed = perf_counter()
            history = []
            completed = 0
            progress_path = folder/"training-progress.pt"
            if progress_path.exists():
                completed,packs,history = load_progress(progress_path,model,optimizer,scheduler,config,args.device)
                print(f"Resuming final training after epoch {completed}",flush=True)
            for epoch in range(completed+1,epochs+1):
                model.train()
                np.random.shuffle(packs)
                losses = []
                for step,indices in enumerate(packs,1):
                    optimizer.zero_grad(set_to_none=True)
                    batch = batch_tensors(training,indices,args.device,tokenizer.pad_token_id)
                    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=args.device=="cuda"):
                        logits = model(*batch)
                    loss = nn.functional.binary_cross_entropy_with_logits(logits,targets[indices])
                    if not torch.isfinite(loss):
                        raise ValueError("Final loss became nonfinite")
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optimizer.step()
                    scheduler.step()
                    losses.append(loss.item())
                    if step%200==0:
                        print(f"FINAL epoch={epoch} step={step}/{len(packs)} loss={np.mean(losses):.5f} elapsed={perf_counter()-elapsed:.1f}s",flush=True)
                history.append({"epoch":epoch,"loss":float(np.mean(losses)),"elapsed":perf_counter()-elapsed})
                print(json.dumps(history[-1]),flush=True)
                (folder/"final-history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
                save_progress(progress_path,model,optimizer,scheduler,epoch,packs,history,config,args.device)
            torch.save({"model":model.state_dict(),"config":config,"epochs":epochs},model_path)
        scores = infer(model,tokenizer,encode_candidates(tokenizer,tg,config["length"]),
                       SimpleNamespace(device=args.device,batch=config["batch"]))
        np.savez(score_path,scores=scores,ids=ids,data_sha256=config["data_sha256"])
    assert len(scores)==len(base)==sum(map(len,tg))
    if not np.isfinite(scores).all() or not ((scores>=0)&(scores<=1)).all():
        raise ValueError("Invalid final probabilities")
    blended = (1-config["weight"])*base+config["weight"]*scores
    answers = predict(tg,blended,config["threshold"],"context")
    before = predict(tg,base,.4,"context")
    write_answer(args.output,test,answers)
    report = {"train_chats":len(train),"test_chats":len(test),"epochs":epochs,
              "mixture":{"baseline":1-config["weight"],"context":config["weight"]},
              "threshold":config["threshold"],"price_count":len(answers)-answers.count("NONE"),
              "changed_from_retrained_baseline":sum(a!=b for a,b in zip(before,answers)),
              "output":str(args.output),"output_sha256":sha(args.output),"model_sha256":sha(model_path),
              "note":"No hidden-test score is available; val/outer metrics belong to held-out experiments."}
    (folder/"final-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--output",type=Path,default=Path("answer.csv"))
    parser.add_argument("--device",default="cuda")
    run(parser.parse_args())
