import time

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.preprocessing import normalize
from tokenizers import Tokenizer

s = ort.SessionOptions()
s.intra_op_num_threads = 6
model = ort.InferenceSession("data/model.onnx", s)
tok = Tokenizer.from_file("data/tokenizer.json")
tok.enable_truncation(max_length=32)
tok.enable_padding()
f = pd.read_csv("data/items.csv", keep_default_na=False)
t = (f.title + " " + f.store).str.strip()
idx = np.argsort(t.str.len().values)
v = np.zeros((len(t), 384), "f")
start = time.time()
for i in range(0, len(t), 128):
    j = idx[i : i + 128]
    b = tok.encode_batch(t.iloc[j].tolist())
    m = np.array([x.attention_mask for x in b])
    z = model.run(
        None,
        {
            "input_ids": np.array([x.ids for x in b]),
            "attention_mask": m,
            "token_type_ids": np.zeros_like(m),
        },
    )[0]
    v[j] = normalize((z * m[:, :, None].astype("f")).sum(1))
    if i % 2560 == 0:
        print(i, time.time() - start, flush=True)
v[t == ""] = 0
np.save("data/v.npy", v)
