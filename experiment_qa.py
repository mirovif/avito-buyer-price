"""SQuAD-initialized QA with explicit CLS/NONE and marginal span supervision."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from transformers import AutoModelForQuestionAnswering,AutoTokenizer,get_linear_schedule_with_warmup

from experiment_context import THRESHOLDS,parameter_groups,settings
from experiment_kaggle import metrics,summary
from experiment_token import batch,encode_windows
from models import predict,split_train
from prices import candidates
from run import paired_interval,transitions
from solution import clean_train,read_chats
from stability import folds


def qa_windows(tokenizer,groups,length):
    question = tokenizer.encode("Какую максимальную цену покупатель предложил заплатить?",add_special_tokens=False)+[tokenizer.sep_token_id]
    shift = len(question)
    windows,refs,count = encode_windows(tokenizer,groups,length-shift)
    result = []
    for ids,mask,targets,category in windows:
        ids = ids[:1]+question+ids[1:]
        mask = np.concatenate([mask[:1],np.zeros(shift,dtype=np.float32),mask[1:]])
        mask[0] = 1.
        targets = np.concatenate([targets[:1],np.zeros((shift,3),dtype=np.float32),targets[1:]])
        result.append((ids,mask,targets,category))
    return result,[(w,j,a+shift,b+shift) for w,j,a,b in refs],count


class QASpanModel(nn.Module):
    def __init__(self,pretrained):
        super().__init__()
        self.encoder = pretrained.base_model
        self.head = pretrained.qa_outputs

    def forward(self,ids,mask):
        return self.head(self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state).float()


def marginal_qa_loss(logits,mask,targets):
    gold = targets[:,:,1:].bool().clone()
    gold[:,0,:] = ~gold.any(1)
    valid_logits = logits.masked_fill(~mask.bool()[:,:,None],-1e4)
    return (torch.logsumexp(valid_logits,1)-torch.logsumexp(valid_logits.masked_fill(~gold,-1e4),1)).mean()


def infer(model,tokenizer,encoded,args):
    windows,refs,count = encoded
    model.eval()
    outputs = [None]*len(windows)
    order = np.argsort([len(w[0]) for w in windows],kind="stable")
    with torch.inference_mode():
        for start in range(0,len(order),args.batch*2):
            indices = order[start:start+args.batch*2]
            ids,_,_ = batch(windows,indices,args.device,tokenizer.pad_token_id)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=args.device=="cuda"):
                z = model(ids,ids.ne(tokenizer.pad_token_id)).cpu().numpy()
            for i,j in enumerate(indices):
                outputs[j] = z[i]
    sums,counts = np.zeros(count),np.zeros(count)
    for w,j,a,b in refs:
        z = outputs[w]
        sums[j] += (z[a,0]+z[b,1]-z[0,0]-z[0,1])/2
        counts[j] += 1
    assert (counts>0).all()
    return 1/(1+np.exp(-np.clip(sums/counts,-30,30)))


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(6)
    train,val = read_chats(args.data,"train"),read_chats(args.data,"val")
    if args.fold:
        fit,dev,test = list(folds(train,val))[args.fold-1]
        cache = np.load(f".cache/fold{args.fold}.npz")
        baseline = (cache["boost"]+cache["bert"])/2
    else:
        fit,dev = split_train(clean_train(train,val))
        test = val
        baseline = (np.load(".cache/review-boost.npz")["s"]+np.load(".cache/review-bert.npz")["s"])/2
    fg,dg,tg = [list(map(candidates,rows)) for rows in (fit,dev,test)]
    fg = [g for g in fg if g and (g[0].chat.target=="NONE" or any(c.text==c.chat.target for c in g))]
    n = sum(map(len,dg))
    assert len(baseline)==sum(map(len,dg+tg))
    folder = Path(".cache/qa")/args.name/f"fold{args.fold}-seed{args.seed}"
    folder.mkdir(parents=True,exist_ok=True)
    config = vars(args)|{"data":str(args.data),"code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    config_path = folder/"config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8"))!=config:
        raise ValueError("Run already has a different configuration")
    config_path.write_text(json.dumps(config,indent=2),encoding="utf-8")
    if (folder/"report.json").exists():
        print((folder/"report.json").read_text(encoding="utf-8"))
        return
    for source in ("experiment_qa.py","experiment_token.py","experiment_context.py"):
        (folder/source).write_bytes(Path(source).read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(args.model,revision=args.revision)
    model = QASpanModel(AutoModelForQuestionAnswering.from_pretrained(args.model,revision=args.revision)).to(args.device)
    training = qa_windows(tokenizer,fg,args.length)[0]
    validation = qa_windows(tokenizer,dg,args.length)
    order = np.argsort([len(w[0]) for w in training],kind="stable")
    packs = [order[i:i+args.batch] for i in range(0,len(order),args.batch)]
    optimizer = torch.optim.AdamW(parameter_groups(model,args.lr))
    scheduler = get_linear_schedule_with_warmup(optimizer,max(1,int(.1*len(packs)*args.epochs)),len(packs)*args.epochs)
    best,history = (-1.,-1.),[]
    elapsed = perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train()
        np.random.shuffle(packs)
        losses = []
        for step,indices in enumerate(packs,1):
            optimizer.zero_grad(set_to_none=True)
            ids,mask,targets = batch(training,indices,args.device,tokenizer.pad_token_id)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=args.device=="cuda"):
                logits = model(ids,ids.ne(tokenizer.pad_token_id))
            loss = marginal_qa_loss(logits,mask,targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            if step%150==0:
                print(f"QA epoch={epoch} step={step}/{len(packs)} loss={np.mean(losses):.5f} elapsed={perf_counter()-elapsed:.1f}s",flush=True)
        scores = infer(model,tokenizer,validation,args)
        selected = settings(dev,dg,scores,baseline[:n])
        standalone = max(metrics(dev,predict(dg,scores,t,"context"))["macro"] for t in THRESHOLDS)
        record = {"epoch":epoch,"loss":float(np.mean(losses)),"standalone_dev":standalone,**selected}
        history.append(record)
        print(json.dumps(record),flush=True)
        (folder/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
        if (selected["dev_macro"],standalone)>best:
            best = (selected["dev_macro"],standalone)
            torch.save({"model":model.state_dict(),"epoch":epoch,"selection":selected,
                        "standalone_dev":standalone},folder/"best.pt")
            np.save(folder/"dev-scores.npy",scores)
    checkpoint = torch.load(folder/"best.pt",map_location=args.device,weights_only=True)
    model.load_state_dict(checkpoint.pop("model"))
    scores = np.concatenate([np.load(folder/"dev-scores.npy"),infer(model,tokenizer,qa_windows(tokenizer,tg,args.length),args)])
    np.savez(folder/"scores.npz",scores=scores,ids=[c.chat_id for c in dev+test])
    selected = checkpoint["selection"]
    mixed = (1-selected["weight"])*baseline[n:]+selected["weight"]*scores[n:]
    answers = predict(tg,mixed,selected["threshold"],"context")
    before = predict(tg,baseline[n:],.4,"context")
    threshold = max(THRESHOLDS,key=lambda t:(metrics(dev,predict(dg,scores[:n],t,"context"))["macro"],-abs(t-.4)))
    result = {"config":config,"selected_epoch":checkpoint["epoch"],"selection":selected,
              "standalone_dev":checkpoint["standalone_dev"],"baseline":summary("BASELINE",test,before),
              "blend":summary("QA BLEND",test,answers),"standalone":summary("QA ALONE",test,predict(tg,scores[n:],threshold,"context")),
              "fixed_broken":transitions(test,before,answers),"delta_ci95":paired_interval(test,answers,before).tolist()}
    (folder/"report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="config"}),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--name",default="mdeberta-qa-squad")
    parser.add_argument("--model",default="timpal0l/mdeberta-v3-base-squad2")
    parser.add_argument("--revision",required=True)
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--length",type=int,default=384)
    parser.add_argument("--batch",type=int,default=12)
    parser.add_argument("--lr",type=float,default=2e-5)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--fold",type=int,choices=[0,1,2,3],default=0)
    parser.add_argument("--device",default="cuda")
    run(parser.parse_args())
