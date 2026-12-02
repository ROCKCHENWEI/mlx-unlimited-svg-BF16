"""[INPUT] 官方 safetensors 文件与已加载的 MLX 参数。
[OUTPUT] 输出逐张量逆映射对照及总体校验结果。
[POS] 在 CPU 对照内存中的实际 BF16 参数位。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from .checkpoint import DEFAULT_DIR, REVISION, WEIGHT_FILE
from .model import load_model

# 直接按官方模块列出卷积，逆变换独立于正向映射实现。
CONVOLUTIONS = {
    "model.sam_model.patch_embed.proj.weight", "model.sam_model.neck.0.weight",
    "model.sam_model.neck.2.weight", "model.sam_model.net_2.weight",
    "model.sam_model.net_3.weight", "model.vision_model.embeddings.patch_embedding.weight",
}


def inverse(name, params):
    if ".mlp.experts." in name:
        _, _, layer, _, _, expert, projection, _ = name.split(".")
        key = f"model.layers.{layer}.mlp.switch_mlp.{projection}.weight"
        return key, params[key][int(expert)]
    value = params[name]
    if name in CONVOLUTIONS:
        value = value.transpose(0, 3, 1, 2)
    return name, value


def compare(model_dir: Path) -> dict:
    mx.set_default_device(mx.cpu)
    model, _, _, _ = load_model(model_dir, quant="bf16")
    params = dict(tree_flatten(model.parameters()))
    seen = set()
    records = []
    total = 0
    with (model_dir / WEIGHT_FILE).open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
        start = stream.tell()
        header.pop("__metadata__", None)
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
            for name, entry in sorted(header.items()):
                key, tensor = inverse(name, params)
                seen.add(key)
                if tensor.dtype != mx.bfloat16 or entry["dtype"] != "BF16" or list(tensor.shape) != entry["shape"]:
                    raise ValueError(f"{name} dtype/shape 映射错误")
                begin, end = entry["data_offsets"]
                expected = np.frombuffer(raw, dtype="<u2", count=(end-begin)//2, offset=start+begin)
                actual = np.asarray(mx.contiguous(tensor).view(mx.uint16)).ravel()
                if not np.array_equal(expected, actual):
                    raise ValueError(f"{name} 逆映射 BF16 位值不一致")
                records.append({"source": name, "mapped": key, "shape": entry["shape"],
                                "sha256": hashlib.sha256(actual).hexdigest()})
                total += actual.size
                del expected, actual
    if (len(records), len(params), total) != (2710, 631, 3336106240) or seen != set(params):
        raise ValueError("张量或参数数量与官方快照不符")
    return {"revision": REVISION, "source_sha256": model.weight_sha256,
            "source_tensors": len(records), "runtime_tensors": len(params),
            "parameters": int(total), "matched_bits": True, "records": records}


def main() -> int:
    from .cli import publish
    parser = argparse.ArgumentParser(description="逐张量核对官方 BF16 位值")
    parser.add_argument("--model", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("目标证据文件已存在")
    report = compare(args.model)
    publish(args.output, json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}))
    return 0
