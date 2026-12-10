"""评估多任务模型：同一个 checkpoint，分别用复制/反转任务标记测试。"""

import os
from argparse import Namespace

os.environ["RWKV_TORCH_FALLBACK"] = "1"
os.environ["RWKV_JIT_ON"] = "0"
os.environ["RWKV_MY_TESTING"] = "x070"
os.environ["RWKV_CTXLEN"] = "19"
os.environ["RWKV_HEAD_SIZE_A"] = "64"
os.environ["RWKV_FLOAT_MODE"] = "fp32"
os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np
import torch

from rwkv_trainer.model.model import RWKV

SEQ_LEN = 8
N_SYMBOLS = 16
SEP = 16
TASK_COPY = 17
TASK_REVERSE = 18
CKPT = "runs/multitask/out/rwkv-final.pth"

args = Namespace(
    my_testing="x070", n_layer=3, n_embd=128, vocab_size=20, ctx_len=19,
    head_size_a=64, dim_att=128, dim_ffn=448, head_qk=0, dropout=0.0,
    grad_cp=0, tiny_att_dim=0, tiny_att_layer=-999, my_pos_emb=0, pre_ffn=0,
    head_size_divisor=8, train_type="", layerwise_lr=0, weight_decay=0.0,
    my_pile_stage=3, my_pile_edecay=0, my_qa_mask=0,
)

model = RWKV(args)
model.load_state_dict(torch.load(CKPT, map_location="cpu"))
model.eval()


@torch.no_grad()
def greedy(task, symbols):
    tokens = [task] + [int(s) + 1 for s in symbols] + [SEP + 1]
    for _ in range(SEQ_LEN):
        logits = model(torch.tensor([tokens], dtype=torch.long))
        tokens.append(int(logits[0, -1].argmax()))
    return [t - 1 if t != 0 else -1 for t in tokens[SEQ_LEN + 2:]]


rng = np.random.default_rng(7)
n_test = 100
seqs = rng.integers(0, N_SYMBOLS, size=(n_test, SEQ_LEN))

for name, task, reverse in [("复制", TASK_COPY, False), ("反转", TASK_REVERSE, True)]:
    exact = token_ok = token_total = 0
    samples = []
    for i, s in enumerate(seqs):
        target = list(s[::-1]) if reverse else list(s)
        pred = greedy(task, s)
        exact += int(pred == target)
        token_ok += sum(int(p == t) for p, t in zip(pred, target))
        token_total += SEQ_LEN
        if i < 3:
            samples.append((list(s), target, pred))
    print(f"[{name}] exact {exact}/{n_test} = {exact / n_test:.1%}, "
          f"token {token_ok}/{token_total} = {token_ok / token_total:.1%}")
    for s, t, p in samples:
        print(f"   {s} -> {t} | {p}  {'OK' if t == p else 'X'}")
