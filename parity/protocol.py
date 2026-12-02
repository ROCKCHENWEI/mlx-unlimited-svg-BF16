"""[INPUT] 位置上限与分段大小。[OUTPUT] 对照位置、分段计划和报告序列化。
[POS] parity 的两个后端复用位置定义；两端独立实施预处理与前向。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import hashlib
import json

import numpy as np


def checkpoints(limit):
    return {i for i in [*range(33),64,128,255,256,257,511,512,1024,2048,4096,8192,9999,10000,10001,limit] if i<=limit}


def token_plan(limit, chunk):
    # 先以生产时的逐 token 方式验证；深前缀按块推进，控制 CPU 内存。
    yield -1, 0
    at=0
    while at < limit:
        end = min(at+(1 if at<32 else chunk), limit)
        yield at, end
        at=end


def save_json(path, data):
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n")
    temporary.replace(path)

def save_arrays(path, **arrays):
    """写入完整 ZIP 后再替换，避免打断时留下残缺证据。"""
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as output:
        np.savez(output, **arrays)
    temporary.replace(path)

def visual_fingerprint(value):
    """固定大小端和 C 布局以比较 CPU 与 MLX 捕获的同形张量。"""
    return hashlib.sha256(np.ascontiguousarray(value, dtype="<f4").tobytes()).hexdigest()


def validate_plan(limit, chunk, greedy_limit):
    if limit < 32 or chunk <= 0 or greedy_limit <= 0:
        raise ValueError("教师步数至少为 32，分块和自由生成上限必须大于零。")
