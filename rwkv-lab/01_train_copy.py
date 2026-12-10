"""从零训练一个极小 RWKV-7：序列复制任务。

任务格式（每个文档）：
    s1 s2 ... s8  SEP  s1 s2 ... s8
其中 s 是 0..15 的符号，SEP=16。
模型只做标准的下一 token 预测；复制能力体现在 SEP 之后能原样输出前 8 个符号。

运行：
    RWKV_TORCH_FALLBACK=1 .venv/bin/python 01_train_copy.py
"""

import os

# 必须在导入 torch / rwkv_trainer 之前设置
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

N_DOCS = 800
COPY_LEN = 8
N_SYMBOLS = 16
SEP = N_SYMBOLS  # 16
VOCAB_MAX = SEP  # IntegerTokenizer 的 max_value

rng = np.random.default_rng(42)

# 每行：8 个随机符号 + SEP + 同样的 8 个符号
symbols = rng.integers(0, N_SYMBOLS, size=(N_DOCS, COPY_LEN))
data = np.concatenate([symbols, np.full((N_DOCS, 1), SEP), symbols], axis=1)
print(f"data shape={data.shape}, seq_len={data.shape[1]}")

tokenizer = IntegerTokenizer(max_value=VOCAB_MAX)
print(f"vocab_size={tokenizer.vocab_size}")

pipeline = RWKVTrainingPipeline(
    work_dir="./runs/copy",
    model_config=ModelConfig(
        model_type="x070",
        n_layer=3,
        n_embd=128,
        ctx_len=18,          # 正好一个文档（17 tokens + EOD）
        head_size_a=64,
    ),
    training_config=TrainingConfig(
        lr_init=1e-3,
        lr_final=1e-4,
        warmup_steps=20,
        micro_bsz=8,
        grad_cp=0,
        precision="fp32",    # CPU 上只能 fp32
        strategy="auto",
        epoch_save=1,
    ),
    data_config=DataConfig(
        # 注意：这里必须等于 ctx_len，否则 magic_prime 会按错误的上下文长度计算
        sequence_length=18,
        n_epochs_duplication=40,  # 增加 token 量，让训练步数足够
    ),
    tokenizer=tokenizer,
)

pipeline.train(data, num_epochs=1)

print("checkpoints:", [str(p) for p in pipeline.list_checkpoints()])
