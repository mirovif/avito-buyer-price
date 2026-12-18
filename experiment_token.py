"""NBME-style dense token tagging with supervised member/start/end channels.

Candidate-centred overlapping windows cover all buyer mentions. Repeated gold
occurrences are all labelled. No target is used to construct inference windows.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from experiment_context import BASE_MODEL, BASE_REVISION, THRESHOLDS, parameter_groups, settings
from experiment_kaggle import metrics, summary
from models import CATEGORIES, predict, split_train
from prices import HIDDEN, candidates
from run import paired_interval, transitions
from solution import clean_train, read_chats
from stability import folds


def encode_windows(tokenizer, groups, length=384):
    windows, references = [], []
    candidate_offset = 0
    for group in groups:
        if not group:
            continue
        chat = group[0].chat
        text, offsets, buyer_regions = "", [], []
        for msg in chat.messages:
            text += "продавец: " if msg.seller else "покупатель: "
            offsets.append(len(text))
            text += HIDDEN.sub(lambda m: " "*len(m[0]), msg.text) + "\n"
            if not msg.seller:
                buyer_regions.append((offsets[-1], len(text)-1))
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, spans = encoded["input_ids"], encoded["offset_mapping"]
        prefix = [tokenizer.cls_token_id] + tokenizer.encode(CATEGORIES[chat.vertical]+". Цена покупателя.", add_special_tokens=False) + [tokenizer.sep_token_id]
        budget = length-len(prefix)-1
        locations = []
        for c in group:
            start, end = offsets[c.index]+c.start, offsets[c.index]+c.end
            hit = [i for i,(a,b) in enumerate(spans) if b>a and a<end and b>start]
            if not hit or hit[-1]-hit[0]+1>budget:
                raise ValueError("Uncovered numeric candidate")
            locations.append((hit[0], hit[-1]))
        # Windows are chosen from input coordinates alone, never gold labels.
        starts = sorted({max(0, min(a-budget//2, len(ids)-budget)) for a,b in locations})
        for lo in starts:
            hi = lo+budget
            row = prefix + ids[lo:hi] + [tokenizer.sep_token_id]
            size = len(row)
            mask = np.zeros(size, dtype=np.float32)
            for i,(a,b) in enumerate(spans[lo:hi],len(prefix)):
                mask[i] = b>a and any(b>x and a<y for x,y in buyer_regions)
            targets = np.zeros((size,3), dtype=np.float32)
            local = []
            for j,((a,b),c) in enumerate(zip(locations,group)):
                if lo <= a <= b < hi:
                    a,b = a-lo+len(prefix), b-lo+len(prefix)
                    local.append((candidate_offset+j,a,b))
                    if c.text == chat.target:
                        targets[a:b+1,0] = 1.
                        targets[a,1] = 1.
                        targets[b,2] = 1.
            if local:
                references.extend((len(windows),j,a,b) for j,a,b in local)
                windows.append((row, mask, targets, chat.vertical))
        candidate_offset += len(group)
    return windows, references, candidate_offset


class TokenModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.hidden_size,3)
        self.dropouts = nn.ModuleList(nn.Dropout(p) for p in (.1,.2,.3,.4,.5))

    def forward(self, ids, mask):
        output = self.encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        hidden = torch.stack(output.hidden_states[-4:]).mean(0)
        if self.training:
            return torch.stack([self.head(drop(hidden)) for drop in self.dropouts]).mean(0).float()
        return self.head(hidden).float()


def batch(windows, indices, device, pad):
    rows = [windows[i] for i in indices]
    ids = nn.utils.rnn.pad_sequence([torch.tensor(r[0]) for r in rows],batch_first=True,padding_value=pad).to(device)
    masks = nn.utils.rnn.pad_sequence([torch.tensor(r[1]) for r in rows],batch_first=True).to(device)
    targets = nn.utils.rnn.pad_sequence([torch.tensor(r[2]) for r in rows],batch_first=True).to(device)
    return ids, masks, targets


def infer(model, tokenizer, encoded, args):
    windows, references, count = encoded
    model.eval()
    outputs = [None]*len(windows)
    order = np.argsort([len(w[0]) for w in windows],kind="stable")
    with torch.inference_mode():
        for begin in range(0,len(order),args.batch*2):
            indices = order[begin:begin+args.batch*2]
            ids,_,_ = batch(windows,indices,args.device,tokenizer.pad_token_id)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=args.device=="cuda"):
                logits = model(ids,ids.ne(tokenizer.pad_token_id)).cpu().numpy()
            for i,j in enumerate(indices):
                outputs[j] = logits[i]
    values, counts = np.zeros(count),np.zeros(count)
    for w,j,a,b in references:
        # Aggregate window evidence in logit space before sigmoid.
        values[j] += (outputs[w][a:b+1,0].mean()+outputs[w][a,1]+outputs[w][b,2])/3
        counts[j] += 1
    if not (counts>0).all():
        raise ValueError("A candidate lost all context windows")
    return 1/(1+np.exp(-np.clip(values/counts,-30,30)))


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
    # Unrecoverable gold groups must not teach the model that every token is negative.
    fg = [g for g in fg if g and (g[0].chat.target=="NONE" or any(c.text==c.chat.target for c in g))]
    n = sum(map(len,dg))
    assert len(baseline) == sum(map(len,dg+tg))
    folder = Path(".cache/token")/args.name/f"fold{args.fold}-seed{args.seed}"
    folder.mkdir(parents=True,exist_ok=True)
    config = vars(args)|{"data":str(args.data),"code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    config_path = folder/"config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8"))!=config:
        raise ValueError("Existing run configuration differs")
    config_path.write_text(json.dumps(config,indent=2),encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(args.model,revision=args.revision)
    model = TokenModel(AutoModel.from_pretrained(args.model,revision=args.revision)).to(args.device)
    training = encode_windows(tokenizer,fg,args.length)[0]
    validation = encode_windows(tokenizer,dg,args.length)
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
            loss = nn.functional.binary_cross_entropy_with_logits(logits,targets,reduction="none",
                                pos_weight=torch.full((3,),4.,device=args.device))
            loss = (loss*mask[:,:,None]).sum()/(mask.sum()*3).clamp_min(1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            if step%150==0:
                print(f"TOKEN epoch={epoch} step={step}/{len(packs)} loss={np.mean(losses):.5f} elapsed={perf_counter()-elapsed:.1f}s",flush=True)
        scores = infer(model,tokenizer,validation,args)
        selected = settings(dev,dg,scores,baseline[:n])
        standalone = max(metrics(dev,predict(dg,scores,t,"context"))["macro"] for t in THRESHOLDS)
        record = {"epoch":epoch,"loss":float(np.mean(losses)),"standalone_dev":standalone,**selected}
        history.append(record)
        print(json.dumps(record),flush=True)
        (folder/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
        key = (selected["dev_macro"],standalone)
        if key>best:
            best = key
            torch.save({"model":model.state_dict(),"epoch":epoch,"selection":selected,
                        "standalone_dev":standalone},folder/"best.pt")
            np.save(folder/"dev-scores.npy",scores)
    checkpoint = torch.load(folder/"best.pt",map_location=args.device,weights_only=True)
    model.load_state_dict(checkpoint.pop("model"))
    scores = np.concatenate([np.load(folder/"dev-scores.npy"),infer(model,tokenizer,encode_windows(tokenizer,tg,args.length),args)])
    np.savez(folder/"scores.npz",scores=scores,ids=[c.chat_id for c in dev+test])
    selected = checkpoint["selection"]
    mixed = (1-selected["weight"])*baseline[n:]+selected["weight"]*scores[n:]
    answers = predict(tg,mixed,selected["threshold"],"context")
    base_answers = predict(tg,baseline[n:],.4,"context")
    t = max(THRESHOLDS,key=lambda t:(metrics(dev,predict(dg,scores[:n],t,"context"))["macro"],-abs(t-.4)))
    result = {"config":config,"selected_epoch":checkpoint["epoch"],"selection":selected,
              "standalone_dev":checkpoint["standalone_dev"],"baseline":summary("BASELINE",test,base_answers),
              "blend":summary("TOKEN BLEND",test,answers),
              "standalone":summary("TOKEN ALONE",test,predict(tg,scores[n:],t,"context")),
              "fixed_broken":transitions(test,base_answers,answers),"delta_ci95":paired_interval(test,answers,base_answers).tolist()}
    (folder/"report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="config"}),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--name",required=True)
    parser.add_argument("--model",default=BASE_MODEL)
    parser.add_argument("--revision",default=BASE_REVISION)
    parser.add_argument("--length",type=int,default=384)
    parser.add_argument("--batch",type=int,default=12)
    parser.add_argument("--epochs",type=int,default=4)
    parser.add_argument("--lr",type=float,default=2e-5)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--fold",type=int,choices=[0,1,2,3],default=0)
    parser.add_argument("--device",default="cuda")
    run(parser.parse_args())
