"""一个模型同时学复制和反转：靠开头的任务标记 token 切换行为。

文档格式：
    [TASK] s1 ... s8 [SEP] 输出
    TASK=17 复制，TASK=18 反转；SEP=16；符号 0..15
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

N_DOCS_PER_TASK = 800
SEQ_LEN = 8
N_SYMBOLS = 16
SEP = 16
TASK_COPY = 17
TASK_REVERSE = 18
VOCAB_MAX = TASK_REVERSE  # 18 -> vocab_size 20

rng = np.random.default_rng(42)


def make_doc(symbols, task):
    out = symbols if task == TASK_COPY else symbols[::-1]
    return np.concatenate([[task], symbols, [SEP], out])


copy_docs = [
    make_doc(rng.integers(0, N_SYMBOLS, size=SEQ_LEN), TASK_COPY)
    for _ in range(N_DOCS_PER_TASK)
]
reverse_docs = [
    make_doc(rng.integers(0, N_SYMBOLS, size=SEQ_LEN), TASK_REVERSE)
    for _ in range(N_DOCS_PER_TASK)
]

data = np.stack(copy_docs + reverse_docs)
rng.shuffle(data)
print(f"data shape={data.shape}, seq_len={data.shape[1]}")

tokenizer = IntegerTokenizer(max_value=VOCAB_MAX)
print(f"vocab_size={tokenizer.vocab_size}")

pipeline = RWKVTrainingPipeline(
    work_dir="./runs/multitask",
    model_config=ModelConfig(
        model_type="x070",
        n_layer=3,
        n_embd=128,
        ctx_len=19,          # 18 tokens + EOD，正好一个文档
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
        sequence_length=19,  # 必须等于 ctx_len
        n_epochs_duplication=20,
    ),
    tokenizer=tokenizer,
)

pipeline.train(data, num_epochs=1)
print("checkpoints:", [str(p) for p in pipeline.list_checkpoints()])
