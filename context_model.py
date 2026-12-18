"""Candidate-centred encoder used by the final solution and its validation."""

import numpy as np
import torch
from torch import nn

from models import CATEGORIES
from prices import HIDDEN


def encode_candidates(tokenizer, groups, max_length=256):
    """Keep the indicated buyer mention even at the end of a long dialogue."""
    rows = []
    for group in groups:
        if not group:
            continue
        chat = group[0].chat
        text, offsets = "", []
        for message in chat.messages:
            text += "продавец: " if message.seller else "покупатель: "
            offsets.append(len(text))
            # Preserve character offsets while removing anonymization markup.
            text += HIDDEN.sub(lambda m: " " * len(m[0]), message.text).replace("[MASK]", "      ") + "\n"
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, spans = encoded["input_ids"], encoded["offset_mapping"]
        prefix = tokenizer.encode(CATEGORIES[chat.vertical] + ". Цена покупателя.", add_special_tokens=False)
        budget = max_length - len(prefix) - 5
        if budget < 8:
            raise ValueError("Context limit is too small")
        for candidate in group:
            start = offsets[candidate.index] + candidate.start
            end = offsets[candidate.index] + candidate.end
            hits = [i for i, (a, b) in enumerate(spans) if b > a and a < end and b > start]
            if not hits or hits[-1] - hits[0] + 1 > budget:
                raise ValueError("Candidate does not fit its context window")
            first, last = hits[0], hits[-1]
            lo = max(0, min(first - budget // 2, len(ids) - budget))
            lo = max(lo, last - budget + 1)
            hi = min(len(ids), lo + budget)
            before = [tokenizer.cls_token_id] + prefix + [tokenizer.sep_token_id] + ids[lo:first]
            marker = len(before)
            row = before + [tokenizer.mask_token_id] + ids[first:last+1]
            bounds = (marker + 1, len(row))
            row += [tokenizer.sep_token_id] + ids[last+1:hi] + [tokenizer.sep_token_id]
            assert len(row) <= max_length
            rows.append((row, marker, bounds))
    return rows


class ContextModel(nn.Module):
    def __init__(self, encoder, pooling="last4"):
        super().__init__()
        self.encoder = encoder
        self.pooling = pooling
        hidden = encoder.config.hidden_size
        self.projection = nn.Sequential(nn.Linear(hidden * 4, hidden // 2), nn.GELU(), nn.LayerNorm(hidden // 2))
        self.output = nn.Linear(hidden // 2, 1)
        self.dropouts = nn.ModuleList(nn.Dropout(p) for p in (.1, .2, .3, .4, .5))

    def forward(self, ids, mask, markers, bounds):
        output = self.encoder(input_ids=ids, attention_mask=mask,
                              output_hidden_states=self.pooling == "last4")
        hidden = (torch.stack(output.hidden_states[-4:]).mean(0)
                  if self.pooling == "last4" else output.last_hidden_state)
        index = torch.arange(len(ids), device=ids.device)
        positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
        member = (positions >= bounds[:, :1]) & (positions < bounds[:, 1:])
        mean = (hidden * member[:, :, None]).sum(1) / member.sum(1, keepdim=True).clamp_min(1)
        maximum = hidden.masked_fill(~member[:, :, None], torch.finfo(hidden.dtype).min).amax(1)
        features = self.projection(torch.cat([hidden[:, 0], hidden[index, markers], mean, maximum], -1))
        if self.training:
            return torch.stack([self.output(drop(features)) for drop in self.dropouts]).mean(0).flatten().float()
        return self.output(features).flatten().float()


def batch_tensors(rows, indices, device, pad_id):
    ids = nn.utils.rnn.pad_sequence([torch.tensor(rows[i][0]) for i in indices],
                                    batch_first=True, padding_value=pad_id).to(device)
    markers = torch.tensor([rows[i][1] for i in indices], device=device)
    bounds = torch.tensor([rows[i][2] for i in indices], device=device)
    return ids, ids.ne(pad_id), markers, bounds


def parameter_groups(model, lr):
    groups = {}
    depth = model.encoder.config.num_hidden_layers
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        rate = lr * 5 if not name.startswith("encoder.") else lr * .9**(depth+1)
        if name.startswith("encoder.") and ".layer." in name:
            layer = int(name.split(".layer.")[1].split(".")[0])
            rate = lr * .9**(depth-1-layer)
        decay = 0. if name.endswith("bias") or "LayerNorm" in name or "layer_norm" in name else .01
        groups.setdefault((rate, decay), []).append(parameter)
    return [{"params": parameters, "lr": rate, "weight_decay": decay}
            for (rate, decay), parameters in groups.items()]


def infer(model, tokenizer, rows, args):
    model.eval()
    scores = np.zeros(len(rows))
    order = np.argsort([len(row[0]) for row in rows], kind="stable")
    with torch.inference_mode():
        for begin in range(0, len(order), args.batch*2):
            indices = order[begin:begin+args.batch*2]
            batch = batch_tensors(rows, indices, args.device, tokenizer.pad_token_id)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                scores[indices] = model(*batch).sigmoid().cpu().numpy()
    return scores
