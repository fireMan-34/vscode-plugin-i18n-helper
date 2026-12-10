"""诊断：教师强制 vs 自由生成。"""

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

COPY_LEN = 8
N_SYMBOLS = 16
SEP = 16
CKPT = "runs/copy/out/rwkv-final.pth"

args = Namespace(
    my_testing="x070", n_layer=3, n_embd=128, vocab_size=18, ctx_len=18,
    head_size_a=64, dim_att=128, dim_ffn=448, head_qk=0, dropout=0.0,
    grad_cp=0, tiny_att_dim=0, tiny_att_layer=-999, my_pos_emb=0, pre_ffn=0,
    head_size_divisor=8, train_type="", layerwise_lr=0, weight_decay=0.0,
    my_pile_stage=3, my_pile_edecay=0, my_qa_mask=0,
)

model = RWKV(args)
model.load_state_dict(torch.load(CKPT, map_location="cpu"))
model.eval()

rng = np.random.default_rng(7)
seqs = rng.integers(0, N_SYMBOLS, size=(100, COPY_LEN))

tf_correct = 0
tf_total = 0
losses = []

with torch.no_grad():
    for s in seqs:
        ids = [int(x) + 1 for x in s] + [SEP + 1] + [int(x) + 1 for x in s]
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        logits = model(x)
        for pos in range(COPY_LEN):
            # 预测位置 8+pos 的 token（即第二个 copy 的第 pos 个）
            pred = int(logits[0, 8 + pos].argmax())
            true = int(y[0, 8 + pos])
            tf_correct += int(pred == true)
            tf_total += 1
        # 只看 copy 部分的 loss
        loss = F.cross_entropy(logits[0, 8:8 + COPY_LEN], y[0, 8:8 + COPY_LEN])
        losses.append(float(loss))

print(f"teacher-forced copy acc: {tf_correct}/{tf_total} = {tf_correct / tf_total:.1%}")
print(f"teacher-forced copy loss: {np.mean(losses):.3f}")
print(f"随机基线: acc={1 / N_SYMBOLS:.1%}, loss={np.log(N_SYMBOLS):.3f}")
