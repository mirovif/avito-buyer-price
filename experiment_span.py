"""Shared-dialogue span model: start/end/member heads plus explicit NONE.

Unlike candidate-context classification, each dialogue is encoded once and
candidate boundaries attend to the same seller/buyer history. Long chats are
truncated without looking at gold labels; uncovered candidates abstain.
"""

from time import perf_counter

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from models import CATEGORIES
from run import flatten
from tinybert import MODEL, REVISION


def encode_dialogue(tokenizer, group, max_length=320):
    chat = group[0].chat
    text = CATEGORIES[chat.vertical]+".\n"
    offsets = []
    for msg in chat.messages:
        text += "продавец: " if msg.seller else "покупатель: "
        offsets.append(len(text))
        text += msg.text+"\n"
    encoded = tokenizer(text, truncation=True, max_length=max_length,
                        return_offsets_mapping=True, return_token_type_ids=False)
    token_offsets = encoded["offset_mapping"]
    spans = []
    for c in group:
        start, end = offsets[c.index]+c.start, offsets[c.index]+c.end
        hits = [i for i,(a,b) in enumerate(token_offsets) if b > a and a < end and b > start]
        if hits and token_offsets[hits[0]][0] <= start and token_offsets[hits[-1]][1] >= end:
            spans.append((hits[0],hits[-1]))
        else:
            spans.append(None)
    return encoded["input_ids"],spans


def score_span(train_groups, test_groups, epochs=4, seed=42, device="cpu",
               model_name=None, revision=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(6)
    model_name = model_name or MODEL
    revision = revision or REVISION
    tokenizer = AutoTokenizer.from_pretrained(model_name,revision=revision)
    encoder = AutoModel.from_pretrained(model_name,revision=revision,
                                        use_safetensors=model_name == MODEL)
    encoder.embeddings.requires_grad_(False)
    head = nn.Sequential(nn.Dropout(.15),nn.Linear(encoder.config.hidden_size,3))
    null_head = nn.Linear(encoder.config.hidden_size,1)
    encoder.to(device)
    head.to(device)
    null_head.to(device)
    train_groups = [g for g in train_groups if g]
    training = [encode_dialogue(tokenizer,g) for g in train_groups]
    keep = [i for i,(g,(_,spans)) in enumerate(zip(train_groups,training))
            if g[0].chat.target == "NONE" or any(s is not None and c.text == c.chat.target
                                                for c,s in zip(g,spans))]
    print(f"SPAN train covered={len(keep)}/{len(train_groups)}",flush=True)
    train_groups = [train_groups[i] for i in keep]
    training = [training[i] for i in keep]
    active_test = [g for g in test_groups if g]
    scoring = [encode_dialogue(tokenizer,g) for g in active_test]
    print(f"SPAN scoring boundaries covered={sum(s is not None for _,ss in scoring for s in ss)}/"
          f"{sum(len(g) for g in active_test)}",flush=True)
    order = np.argsort([len(row) for row,_ in training],kind="stable")
    batch_size = 12 if device == "cuda" else 24
    packs = [order[i:i+batch_size] for i in range(0,len(order),batch_size)]
    optimizer = torch.optim.AdamW([
        {"params":encoder.encoder.parameters(),"lr":6e-5 if "tiny" in model_name else 2e-5},
        {"params":list(head.parameters())+list(null_head.parameters()),"lr":7e-4}])
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer,start_factor=1.,end_factor=.1,
                                                   total_iters=epochs*len(packs))

    def forward(data,indices):
        ids = nn.utils.rnn.pad_sequence([torch.tensor(data[i][0]) for i in indices],
                                        batch_first=True,padding_value=0).to(device)
        with torch.autocast("cuda",dtype=torch.bfloat16,
                            enabled=device == "cuda" and torch.cuda.is_bf16_supported()):
            hidden = encoder(input_ids=ids,attention_mask=ids.ne(0)).last_hidden_state
            tokens,nulls = head(hidden),null_head(hidden[:,0]).flatten()
        return tokens.float(),nulls.float()

    def span_logits(tokens,spans):
        return torch.stack([(tokens[a,0]+tokens[b,1]+tokens[a:b+1,2].mean())/3
                            if s is not None else tokens.new_tensor(-30.)
                            for s in spans for a,b in [s if s is not None else (0,0)]])

    elapsed = perf_counter()
    for epoch in range(epochs):
        encoder.train()
        head.train()
        null_head.train()
        np.random.shuffle(packs)
        losses = []
        for indices in packs:
            optimizer.zero_grad(set_to_none=True)
            tokens,nulls = forward(training,indices)
            batch_losses = []
            for j,i in enumerate(indices):
                group = train_groups[i]
                ids,spans = training[i]
                z = torch.cat([span_logits(tokens[j],spans),nulls[j:j+1]])
                gold = [k for k,(c,s) in enumerate(zip(group,spans))
                        if s is not None and c.text == c.chat.target]
                target = gold if gold else [len(group)]
                loss = torch.logsumexp(z,0)-torch.logsumexp(z[target],0)
                # Auxiliary token-boundary losses, with CLS as the null boundary.
                for channel in (0,1):
                    positions = list({spans[k][channel] for k in gold}) if gold else [0]
                    token_z = tokens[j,:len(ids),channel]
                    loss = loss+.15*(torch.logsumexp(token_z,0)-torch.logsumexp(token_z[positions],0))
                batch_losses.append(loss)
            loss = torch.stack(batch_losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters())+list(head.parameters())+
                                          list(null_head.parameters()),1.)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        print(f"SPAN epoch={epoch+1}/{epochs} loss={np.mean(losses):.5f} elapsed={perf_counter()-elapsed:.1f}s",flush=True)
    encoder.eval()
    head.eval()
    null_head.eval()
    outputs = [None]*len(scoring)
    order = np.argsort([len(row) for row,_ in scoring],kind="stable")
    with torch.inference_mode():
        for begin in range(0,len(order),32):
            indices = order[begin:begin+32]
            tokens,nulls = forward(scoring,indices)
            for j,i in enumerate(indices):
                outputs[i] = (span_logits(tokens[j],scoring[i][1])-nulls[j]).sigmoid().cpu().numpy()
    return np.concatenate(outputs)
