"""[INPUT] 五张固定底稿与隔离的 CPU、MLX 环境。
[OUTPUT] 原图预处理像素、BF16 位模式、前缀及视觉掩码的对照摘要。
[POS] 在加载推理权重之前检查输入一致性。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parent / 'model'


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def oracle(path):
    import torch
    from torchvision.transforms.functional import normalize, to_tensor
    from transformers import AutoTokenizer

    with Image.open(path) as opened:
        rgba = ImageOps.exif_transpose(opened).convert('RGBA')
        rgb = Image.new('RGB', rgba.size, 'white')
        rgb.paste(rgba, mask=rgba.getchannel('A'))
        canvas = ImageOps.pad(rgb, (2048, 2048), Image.Resampling.BICUBIC, (127,127,127))
    values = normalize(to_tensor(canvas), (0.5,)*3, (0.5,)*3)
    bits = values.bfloat16().view(torch.int16).permute(1,2,0).numpy()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    suffix = tokenizer.encode(' SVG:', add_special_tokens=False)
    ids = [0] + [128815]*1057 + suffix
    return np.asarray(canvas), bits, ids, [False] + [True]*1057 + [False]*len(suffix)


def target(path):
    import mlx.core as mx
    from mlx_unlimited_svg.preprocess import prepare_image, image_to_mlx, load_tokenizer, tokenize_multimodal_prompt

    canvas = prepare_image(path)
    bits = np.asarray(image_to_mlx(canvas).view(mx.uint16))[0]
    ids, mask, _ = tokenize_multimodal_prompt(load_tokenizer(MODEL))
    return np.asarray(canvas), bits, ids, mask


def main():
    records = {}
    compute = {'cpu':oracle, 'mlx':target}[sys.argv[1]]
    for path in sorted((ROOT/'inputs').glob('[0-9]*')):
        canvas, bits, ids, mask = compute(path)
        records[path.name] = dict(rgb=digest(canvas), normalized_bf16=digest(bits),
                                  ids=digest(np.array(ids, dtype='<i4')), mask=digest(np.asarray(mask, dtype=np.bool_)))
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
