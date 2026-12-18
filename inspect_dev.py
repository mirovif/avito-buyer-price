"""Private dev-only diagnostic; never opens val labels for error inspection."""

import json
from pathlib import Path
import numpy as np
from models import predict,split_train
from prices import candidates
from solution import clean_train,read_chats

data = next(Path(".").glob("Данные*.zip"))
_,dev = split_train(clean_train(read_chats(data,"train"),read_chats(data,"val")))
groups = list(map(candidates,dev))
n = sum(map(len,groups))
base = (np.load(".cache/review-boost.npz")["s"][:n]+np.load(".cache/review-bert.npz")["s"][:n])/2
new = np.load(".cache/context/rubert-context-last4/fold0-seed42/scores.npz")["scores"][:n]
before = predict(groups,base,.4,"context")
after = predict(groups,new,.35,"context")
offset,count = 0,0
for chat,group,a,b in zip(dev,groups,before,after):
    raw = new[offset:offset+len(group)]
    offset += len(group)
    if chat.vertical!="Services" or b==chat.target:
        continue
    print(json.dumps({"target":chat.target,"baseline":a,"neural":b,
          "messages":[{"seller":m.seller,"text":m.text[:450]} for m in chat.messages],
          "candidates":[(c.text,round(float(p),3)) for c,p in zip(group,raw)]},ensure_ascii=False))
    count += 1
    if count>=14:
        break
