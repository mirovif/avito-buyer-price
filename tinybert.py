"""Небольшой контекстный классификатор. Требует requirements-bert.txt."""

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from models import context

MODEL = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
BATCH = 48


def encode(tokenizer, items):
    ids = tokenizer(
        [context(c) for c in items],
        max_length=80,
        truncation=True,
        return_attention_mask=False,
    )["input_ids"]
    return [(row, row.index(tokenizer.mask_token_id)) for row in ids]


def batches(data, shuffle=False):
    # Группировка по длине уменьшает объём вычислений на паддинге.
    order = np.argsort([len(row) for row, _ in data], kind="stable")
    starts = list(range(0, len(order), BATCH))
    if shuffle:
        np.random.shuffle(starts)
    for start in starts:
        indices = order[start : start + BATCH]
        rows = [torch.tensor(data[i][0]) for i in indices]
        ids = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0)
        positions = [data[i][1] for i in indices]
        yield indices, ids, positions


def score_bert(train, test):
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    encoder = AutoModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True)
    encoder.embeddings.requires_grad_(False)
    head = nn.Sequential(nn.Dropout(0.15), nn.Linear(encoder.config.hidden_size, 1))

    def logits(ids, positions):
        hidden = encoder(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state
        return head(hidden[torch.arange(len(ids)), positions]).flatten()

    training, scoring = encode(tokenizer, train), encode(tokenizer, test)
    targets = torch.tensor([c.text == c.chat.target for c in train], dtype=torch.float)
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder.encoder.parameters(), "lr": 8e-5},
            {"params": head.parameters(), "lr": 7e-4},
        ]
    )
    epochs = 3
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1,
        end_factor=0.1,
        total_iters=epochs * ((len(train) + BATCH - 1) // BATCH),
    )
    encoder.train()
    for epoch in range(epochs):
        losses = []
        for indices, ids, positions in batches(training, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits(ids, positions), targets[indices]
            )
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        print(f"RuBERT {epoch + 1}/{epochs} | loss {np.mean(losses):.4f}", flush=True)

    encoder.eval()
    head.eval()
    scores = np.zeros(len(test))
    with torch.inference_mode():
        for indices, ids, positions in batches(scoring):
            scores[indices] = logits(ids, positions).sigmoid().numpy()
    return scores
