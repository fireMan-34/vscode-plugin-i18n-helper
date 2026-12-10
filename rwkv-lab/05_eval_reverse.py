"""评估反转任务：教师强制 + 贪心自由生成。"""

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
import torch.nn.functional as F

from rwkv_trainer.model.model import RWKV

SEQ_LEN = 8
N_SYMBOLS = 16
SEP = 16
VOCAB_SIZE = 18
CKPT = "runs/reverse/out/rwkv-final.pth"

args = Namespace(
    my_testing="x070", n_layer=3, n_embd=128, vocab_size=VOCAB_SIZE, ctx_len=18,
    head_size_a=64, dim_att=128, dim_ffn=448, head_qk=0, dropout=0.0,
    grad_cp=0, tiny_att_dim=0, tiny_att_layer=-999, my_pos_emb=0, pre_ffn=0,
    head_size_divisor=8, train_type="", layerwise_lr=0, weight_decay=0.0,
    my_pile_stage=3, my_pile_edecay=0, my_qa_mask=0,
)

model = RWKV(args)
model.load_state_dict(torch.load(CKPT, map_location="cpu"))
model.eval()

rng = np.random.default_rng(7)
n_test = 100
seqs = rng.integers(0, N_SYMBOLS, size=(n_test, SEQ_LEN))


@torch.no_grad()
def greedy(symbols):
    tokens = [int(s) + 1 for s in symbols] + [SEP + 1]
    for _ in range(SEQ_LEN):
        logits = model(torch.tensor([tokens], dtype=torch.long))
        tokens.append(int(logits[0, -1].argmax()))
    out = tokens[SEQ_LEN + 1:]
    return [t - 1 if t != 0 else -1 for t in out]


tf_correct = tf_total = 0
tf_losses = []
exact = token_ok = token_total = 0
samples = []

with torch.no_grad():
    for i, s in enumerate(seqs):
        target = list(s[::-1])
        ids = [int(x) + 1 for x in s] + [SEP + 1] + [int(x) + 1 for x in target]
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        logits = model(x)

        for pos in range(SEQ_LEN):
            tf_correct += int(int(logits[0, SEQ_LEN + pos].argmax()) == int(y[0, SEQ_LEN + pos]))
            tf_total += 1
        tf_losses.append(float(F.cross_entropy(
            logits[0, SEQ_LEN:SEQ_LEN + SEQ_LEN], y[0, SEQ_LEN:SEQ_LEN + SEQ_LEN]
        )))

        pred = greedy(s)
        exact += int(pred == target)
        token_ok += sum(int(p == t) for p, t in zip(pred, target))
        token_total += SEQ_LEN
        if i < 5:
            samples.append((list(s), target, pred))

print(f"teacher-forced copy acc: {tf_correct}/{tf_total} = {tf_correct / tf_total:.1%}")
print(f"teacher-forced copy loss: {np.mean(tf_losses):.3f}")
print(f"greedy exact match     : {exact}/{n_test} = {exact / n_test:.1%}")
print(f"greedy token acc       : {token_ok}/{token_total} = {token_ok / token_total:.1%}")
print(f"随机基线: acc={1 / N_SYMBOLS:.1%}, loss={np.log(N_SYMBOLS):.3f}")
print("\n样例（输入 -> 目标 | 预测）:")
for s, t, p in samples:
    print(f"  {s} -> {t} | {p}  {'OK' if t == p else 'X'}")
