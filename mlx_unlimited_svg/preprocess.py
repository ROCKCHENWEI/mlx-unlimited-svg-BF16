"""[INPUT] Pillow 图像、分词器或解码原文。
[OUTPUT] 生成像素、图像占位或完整 SVG 根元素。
[POS] 连接文件输入、模型编码与 XML 验收。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import List, Tuple, Union
from xml.etree import ElementTree

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps
from tokenizers import Tokenizer


DEFAULT_PROMPT = "<image> SVG:"
IMAGE_TOKEN = "<image>"
IMAGE_TOKEN_ID = 128815
STOP_STR = "<｜end▁of▁sentence｜>"


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so alpha channels do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_image(
    image_or_path: Union[str, Path, Image.Image],
    size: int = 2048,
    pad_color: Tuple[int, int, int] = (127, 127, 127),
) -> Image.Image:
    """Apply EXIF transpose, white alpha compositing, and bicubic square letterbox padding."""
    if isinstance(image_or_path, Image.Image):
        img = ImageOps.exif_transpose(image_or_path)
        flattened = flatten_alpha(img)
    else:
        with Image.open(image_or_path) as opened:
            img = ImageOps.exif_transpose(opened)
            flattened = flatten_alpha(img)

    return ImageOps.pad(
        flattened,
        (size, size),
        method=Image.Resampling.BICUBIC,
        color=pad_color,
    )


def image_to_mlx(
    pil_image: Image.Image,
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Convert an RGB PIL image to normalized NHWC (1, H, W, 3) MLX array."""
    rgb = pil_image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    return mx.array(arr[None, ...]).astype(dtype)


def load_tokenizer(model_dir: str | Path) -> Tokenizer:
    """Load HuggingFace fast tokenizer.json without importing transformers/torch."""
    tok_path = Path(model_dir) / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")
    return Tokenizer.from_file(str(tok_path))


def tokenize_multimodal_prompt(
    tokenizer: Tokenizer,
    prompt: str = DEFAULT_PROMPT,
    image_size: int = 2048,
    patch_size: int = 16,
    downsample_ratio: int = 4,
    bos_token_id: int = 0,
    image_token_id: int = IMAGE_TOKEN_ID,
) -> Tuple[List[int], List[bool], int]:
    """Match upstream `modeling_unlimitedsvg.py` plain SFT prompt tokenization.

    For 2048x2048 with patch_size=16, downsample_ratio=4:
    num_queries = 32 -> (32 + 1) * 32 + 1 = 1057 visual placeholder tokens
    (1024 grid tokens + 32 row-end newline tokens + 1 view separator).
    """
    clean_prompt = prompt.strip()
    if IMAGE_TOKEN not in clean_prompt:
        ids = [bos_token_id] + tokenizer.encode(clean_prompt, add_special_tokens=False).ids
        return ids, [False] * len(ids), 0

    text_splits = clean_prompt.split(IMAGE_TOKEN)
    if len(text_splits) != 2:
        raise ValueError(f"Expected exactly 1 {IMAGE_TOKEN} placeholder, got {len(text_splits) - 1}")

    num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
    tokenized_image = ([image_token_id] * num_queries + [image_token_id]) * num_queries
    tokenized_image += [image_token_id]

    prefix_ids = tokenizer.encode(text_splits[0], add_special_tokens=False).ids if text_splits[0] else []
    suffix_ids = tokenizer.encode(text_splits[1], add_special_tokens=False).ids if text_splits[1] else []

    input_ids = [bos_token_id] + prefix_ids + tokenized_image + suffix_ids
    images_seq_mask = (
        [False]
        + [False] * len(prefix_ids)
        + [True] * len(tokenized_image)
        + [False] * len(suffix_ids)
    )
    return input_ids, images_seq_mask, len(tokenized_image)


def strip_stop_str(text: str) -> str:
    if text.endswith(STOP_STR):
        text = text[: -len(STOP_STR)]
    return text.strip()


def extract_svg(raw_text: str, validate_xml: bool = True) -> str:
    """Extract the <svg ...>...</svg> block and validate well-formed XML."""
    begin = re.search(r"<(?:[A-Za-z_][\w.-]*:)?svg(?=[\s/>])", raw_text)
    if begin is None:
        raise ValueError("缺少 SVG 根元素")
    source = raw_text[begin.start():]
    parser = ElementTree.XMLPullParser(events=("start", "end"))
    root = None
    cursor = 0
    for boundary in re.finditer(r"/>|</(?:[A-Za-z_][\w.-]*:)?svg\s*>", source):
        end = boundary.end()
        parser.feed(source[cursor:end])
        parser.flush()
        cursor = end
        for event, node in parser.read_events():
            if root is None and event == "start":
                root = node
                if root.tag not in ("svg", "{http://www.w3.org/2000/svg}svg"):
                    raise ValueError("无效的 SVG 根命名空间")
            if event == "end" and node is root:
                parser.close()
                return source[:end]
    parser.feed(source[cursor:])
    parser.close()
    raise ValueError("SVG 根元素未闭合")
