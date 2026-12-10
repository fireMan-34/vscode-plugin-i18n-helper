"""评估“用分隔符区分任务”的多任务模型。"""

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

SEQ_LEN = 8
N_SYMBOLS = 16
SEP_COPY = 16
SEP_REVERSE = 17
CKPT = "runs/multitask_sep/out/rwkv-final.pth"

args = Namespace(
    my_testing="x070", n_layer=3, n_embd=128, vocab_size=19, ctx_len=18,
    head_size_a=64, dim_att=128, dim_ffn=448, head_qk=0, dropout=0.0,
    grad_cp=0, tiny_att_dim=0, tiny_att_layer=-999, my_pos_emb=0, pre_ffn=0,
    head_size_divisor=8, train_type="", layerwise_lr=0, weight_decay=0.0,
    my_pile_stage=3, my_pile_edecay=0, my_qa_mask=0,
)

model = RWKV(args)
model.load_state_dict(torch.load(CKPT, map_location="cpu"))
model.eval()


@torch.no_grad()
def greedy(sep, symbols):
    tokens = [int(s) + 1 for s in symbols] + [sep + 1]
    for _ in range(SEQ_LEN):
        logits = model(torch.tensor([tokens], dtype=torch.long))
        tokens.append(int(logits[0, -1].argmax()))
    return [t - 1 if t != 0 else -1 for t in tokens[SEQ_LEN + 1:]]


rng = np.random.default_rng(7)
n_test = 100
seqs = rng.integers(0, N_SYMBOLS, size=(n_test, SEQ_LEN))

for name, sep, reverse in [("复制", SEP_COPY, False), ("反转", SEP_REVERSE, True)]:
    exact = token_ok = token_total = 0
    samples = []
    for i, s in enumerate(seqs):
        target = list(s[::-1]) if reverse else list(s)
        pred = greedy(sep, s)
        exact += int(pred == target)
        token_ok += sum(int(p == t) for p, t in zip(pred, target))
        token_total += SEQ_LEN
        if i < 3:
            samples.append((list(s), target, pred))
    print(f"[{name}] exact {exact}/{n_test} = {exact / n_test:.1%}, "
          f"token {token_ok}/{token_total} = {token_ok / token_total:.1%}")
    for s, t, p in samples:
        print(f"   {s} -> {t} | {p}  {'OK' if t == p else 'X'}")
