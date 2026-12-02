"""[INPUT] 固定官方权重、CPU 参考环境与 2048 黑白等半图。
[OUTPUT] 对照两端真实前向的首层输入与零和判据。
[POS] 在首层解码前终止，独立验收图像占位分支。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class Captured(Exception):
    """首层输入已抓取。"""


def check(side):
    import numpy as np
    from PIL import Image
    image = Image.new("RGB", (2048, 2048), "black")
    image.paste("white", (0, 0, 1024, 2048))
    output = {}
    def stash(value):
        output["embeds_shape"] = list(value.shape)
        output["embeds_sha256"] = hashlib.sha256(value.tobytes()).hexdigest()
        raise Captured

    def unexpected(*a):
        raise AssertionError("等半黑白图调用了 SAM")

    try:
        if side == "torch":
            import importlib
            import torch
            from transformers import AutoTokenizer
            sys.path.insert(0, str(ROOT/"parity"))
            from probe_cpu import load_reference
            torch.set_num_threads(2)
            model = load_reference(ROOT/"model")
            tok = AutoTokenizer.from_pretrained(ROOT/"model", local_files_only=True, trust_remote_code=True)
            transform = importlib.import_module(type(model).__module__).BasicImageTransform()
            pixels = transform(image)[None].to(torch.bfloat16)
            output["sum_bf16"] = float(torch.sum(pixels).item())
            ids = torch.tensor([[0] + [128815]*1057 + tok.encode(" SVG:",add_special_tokens=False)])
            def capture(module, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                stash(x.detach().cpu().contiguous().view(torch.uint16).numpy())
            model.model.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
            model.model.sam_model.register_forward_pre_hook(unexpected)
            with torch.inference_mode():
                model.model(input_ids=ids, images=[(torch.zeros_like(pixels), pixels)],
                            images_seq_mask=ids==128815, images_spatial_crop=torch.tensor([[1,1]]),
                            use_cache=False)
        else:
            import mlx.core as mx
            from mlx_unlimited_svg import load_model, generate_svg
            from mlx_unlimited_svg.preprocess import image_to_mlx
            mx.set_default_device(mx.cpu)
            pixels = image_to_mlx(image)
            output["sum_bf16"] = float(mx.sum(pixels.transpose(0,3,1,2).astype(mx.float32)).astype(mx.bfloat16).item())
            model, tok, *_ = load_model(ROOT/"model")
            def capture(self, input_ids=None, inputs_embeds=None, cache=None):
                stash(np.asarray(mx.contiguous(inputs_embeds).view(mx.uint16)))
            with patch.object(type(model.model), "forward_decoder", capture), patch.object(type(model), "encode_image", unexpected):
                generate_svg(model, tok, image, max_new_tokens=1)
    except Captured:
        return output
    raise AssertionError("没有捕获首层输入")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--side", choices=["torch", "mlx"])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.side:
        print(json.dumps(check(args.side)))
    else:
        if not args.output:
            p.error("指定新报告路径 --output")
        from mlx_unlimited_svg.cli import publish
        sides = {}
        for name, venv in [("torch", "parity"), ("mlx", ".")]:
            reply = subprocess.check_output([str(ROOT/venv/".venv/bin/python"), __file__, "--side", name],
                                           env={**os.environ, "HF_HUB_OFFLINE":"1", "HF_HOME":str(ROOT/"parity/.hf")}, text=True)
            sides[name] = json.loads(reply.splitlines()[-1])
        if sides["torch"] != sides["mlx"] or sides["torch"]["sum_bf16"] != 0:
            raise ValueError(f"零和分支有差异 {sides}")
        report = {"source": "2048x2048 RGB, left white half and right black half",
                  "sam_invocations": 0, "exact_bf16_embedding_match": True, **sides}
        publish(args.output, json.dumps(report, indent=2)+"\n")
        print(json.dumps(report))
