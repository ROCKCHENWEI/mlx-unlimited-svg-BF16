"""[INPUT] 已存 CPU 视觉向量、注入实验的归档首步 logits。
[OUTPUT] 向量摘要、重放首步 logits 的逐元素相等证明。
[POS] parity 只读验证早期注入实验的来源。新实验在注入时写摘要。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_unlimited_svg.model import load_model
from mlx_unlimited_svg.preprocess import tokenize_multimodal_prompt

from protocol import save_json, visual_fingerprint

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    model, tokenizer, _, _ = load_model(str(ROOT.parent / "model"), quant="bf16")
    ids, mask, count = tokenize_multimodal_prompt(tokenizer)
    for folder in args.runs:
        cpu_path = folder / "cpu" / "vision.npz"
        mixed = folder / "mlx-cpu-vision"
        with np.load(cpu_path) as source:
            v = source["visual"]
        assert list(v.shape) == [count, 1280]
        embeddings = model.model.build_inputs_embeds(mx.array([ids], dtype=mx.int32),
            np.asarray(mask), mx.array(v).astype(mx.bfloat16))
        cache = model.make_cache()
        hidden = model.model.forward_decoder(inputs_embeds=embeddings, cache=cache)[:, -1:, :]
        actual = np.asarray(model.lm_head(hidden)[0,0].astype(mx.float32))
        with np.load(mixed / "decoder.npz") as doc:
            saved = doc["0"]
        if not np.array_equal(saved, actual):
            raise ValueError(f"{folder} 注入的首步全部 logits 未通过逐元素验证")
        evidence = {"source":str(cpu_path.resolve()), "shape":list(v.shape),
            "visual_sha256":visual_fingerprint(v), "method":"replayed_archived_step0",
            "step0_logits_exact":True, "step0_vocab":len(actual),
            "step0_sha256":visual_fingerprint(actual)}
        save_json(mixed/"injection-binding.json", evidence)
        print(folder.name, evidence["method"], evidence["step0_sha256"])


if __name__=="__main__":
    main()
