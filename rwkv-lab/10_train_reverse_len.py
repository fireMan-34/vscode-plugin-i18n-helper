"""按长度训练反转任务：SEQ_LEN 控制符号个数，token 预算固定。

用法：
    SEQ_LEN=16 RWKV_TORCH_FALLBACK=1 .venv/bin/python 10_train_reverse_len.py
"""

import os

os.environ["RWKV_TORCH_FALLBACK"] = "1"
os.environ["RWKV_JIT_ON"] = "0"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np

from rwkv_trainer import (
    DataConfig,
    IntegerTokenizer,
    ModelConfig,
    RWKVTrainingPipeline,
    TrainingConfig,
)

SEQ_LEN = int(os.environ.get("SEQ_LEN", "16"))
N_DOCS = 4000
N_SYMBOLS = 16
SEP = 16
VOCAB_MAX = SEP
# 文档：SEQ_LEN + SEP + SEQ_LEN = 2L+1 个 token，转换器再加 1 个 EOD
CTX_LEN = 2 * SEQ_LEN + 2
TOKEN_BUDGET = 816_000

rng = np.random.default_rng(42)
symbols = rng.integers(0, N_SYMBOLS, size=(N_DOCS, SEQ_LEN))
data = np.concatenate(
    [symbols, np.full((N_DOCS, 1), SEP), symbols[:, ::-1]], axis=1
)
n_dup = max(1, round(TOKEN_BUDGET / (N_DOCS * CTX_LEN)))
print(f"SEQ_LEN={SEQ_LEN}, doc_len={data.shape[1]}, ctx={CTX_LEN}, "
      f"docs={N_DOCS}, dup={n_dup}, tokens≈{N_DOCS * CTX_LEN * n_dup}")

tokenizer = IntegerTokenizer(max_value=VOCAB_MAX)

pipeline = RWKVTrainingPipeline(
    work_dir=f"./runs/reverse_len{SEQ_LEN}",
    model_config=ModelConfig(
        model_type="x070",
        n_layer=3,
        n_embd=128,
        ctx_len=CTX_LEN,
        head_size_a=64,
    ),
    training_config=TrainingConfig(
        lr_init=1e-3,
        lr_final=1e-4,
        warmup_steps=20,
        micro_bsz=8,
        grad_cp=0,
        precision="fp32",
        strategy="auto",
        epoch_save=1,
    ),
    data_config=DataConfig(
        sequence_length=CTX_LEN,  # 必须等于 ctx_len
        n_epochs_duplication=n_dup,
    ),
    tokenizer=tokenizer,
)

pipeline.train(data, num_epochs=1)
print("checkpoints:", [str(p) for p in pipeline.list_checkpoints()])
