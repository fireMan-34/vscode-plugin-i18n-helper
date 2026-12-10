"""评估复制任务：加载 rwkv-final.pth，贪心解码 SEP 之后的 8 个符号。"""

import os
from argparse import Namespace

os.environ["RWKV_TORCH_FALLBACK"] = "1"
os.environ["RWKV_JIT_ON"] = "0"
os.environ["RWKV_MY_TESTING"] = "x070"
os.environ["RWKV_CTXLEN"] = "18"
os.environ["RWKV_HEAD_SIZE_A"] = "64"
os.environ["RWKV_FLOAT_MODE"] = "fp32"
os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np
import torch

from rwkv_trainer.model.model import RWKV

COPY_LEN = 8
N_SYMBOLS = 16
SEP = 16
VOCAB_SIZE = 18
CKPT = "runs/copy/out/rwkv-final.pth"

args = Namespace(
    my_testing="x070",
    n_layer=3,
    n_embd=128,
    vocab_size=VOCAB_SIZE,
    ctx_len=18,
    head_size_a=64,
    dim_att=128,
    dim_ffn=448,
    head_qk=0,
    dropout=0.0,
    grad_cp=0,
    tiny_att_dim=0,
    tiny_att_layer=-999,
    my_pos_emb=0,
    pre_ffn=0,
    head_size_divisor=8,
    train_type="",
    layerwise_lr=0,
    weight_decay=0.0,
    my_pile_stage=3,
    my_pile_edecay=0,
    my_qa_mask=0,
)

model = RWKV(args)
state = torch.load(CKPT, map_location="cpu")
model.load_state_dict(state)
model.eval()


@torch.no_grad()
def generate(symbols):
    # token = value + 1（0 保留给 end_of_doc）
    tokens = [int(s) + 1 for s in symbols] + [SEP + 1]
    for _ in range(COPY_LEN):
        logits = model(torch.tensor([tokens], dtype=torch.long))
        nxt = int(logits[0, -1].argmax())
        tokens.append(nxt)
    out = tokens[len(symbols) + 1:]
    # 解码：0 是 end_of_doc，视为无效输出
    return [t - 1 if t != 0 else -1 for t in out]


rng = np.random.default_rng(7)
n_test = 100
seqs = rng.integers(0, N_SYMBOLS, size=(n_test, COPY_LEN))

exact = 0
token_ok = 0
token_total = 0
samples = []

for i, s in enumerate(seqs):
    pred = generate(s)
    ok = pred == list(s)
    exact += int(ok)
    token_ok += sum(int(p == t) for p, t in zip(pred, s))
    token_total += COPY_LEN
    if i < 5:
        samples.append((list(s), pred, ok))

print(f"exact match: {exact}/{n_test} = {exact / n_test:.1%}")
print(f"token acc  : {token_ok}/{token_total} = {token_ok / token_total:.1%}")
print("\n样例（输入 -> 输出, 是否正确）:")
for s, p, ok in samples:
    print(f"  {s} -> {p}  {'OK' if ok else 'X'}")
