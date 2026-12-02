"""[INPUT] 上游模型与合成数据。
[OUTPUT] 检验预处理、注意力、缓存及量化。
[POS] 保存移植来源的回归基线。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

from mlx_unlimited_svg.config import UnlimitedSVGConfig
from mlx_unlimited_svg.model import UnlimitedSVGMLX, generate_svg, load_model, quantize_and_save
from mlx_unlimited_svg.preprocess import (
    DEFAULT_PROMPT,
    IMAGE_TOKEN_ID,
    extract_svg,
    flatten_alpha,
    image_to_mlx,
    prepare_image,
    tokenize_multimodal_prompt,
)
from mlx_unlimited_svg.vision import bicubic_resize_nhwc, linear_interpolate_1d


REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_cached_snapshot() -> Path | None:
    hub_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--baidu--Unlimited-SVG" / "snapshots"
    if not hub_root.exists():
        return None
    for snap in sorted(hub_root.iterdir()):
        if any(sf.stat().st_size > 6_000_000_000 for sf in snap.glob("model*.safetensors")):
            return snap
    return None


def test_zero_torch_import_in_mlx_package() -> None:
    """Ensure importing and constructing pure MLX package never imports torch/CUDA/transformers."""
    code = (
        "import sys; "
        "import mlx_unlimited_svg; "
        "from mlx_unlimited_svg.config import UnlimitedSVGConfig; "
        "from mlx_unlimited_svg.model import UnlimitedSVGMLX; "
        "cfg = UnlimitedSVGConfig(); "
        "m = UnlimitedSVGMLX(cfg); "
        "assert 'torch' not in sys.modules, f'Unexpected torch import: {sys.modules}'; "
        "assert 'torchvision' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "print('ZERO_TORCH_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), check=True, capture_output=True, text=True)
    assert "ZERO_TORCH_OK" in proc.stdout


def test_preprocess_alpha_and_letterbox(tmp_path: Path) -> None:
    """Alpha channels composite onto white and non-square images pad to 2048x2048 gray (127,127,127)."""
    rgba = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
    for x in range(50, 150):
        for y in range(20, 80):
            rgba.putpixel((x, y), (200, 40, 20, 255))
    img_path = tmp_path / "alpha.png"
    rgba.save(img_path)

    padded = prepare_image(img_path, size=2048)
    assert padded.size == (2048, 2048)
    assert padded.mode == "RGB"
    # Top padding region must be (127, 127, 127)
    assert padded.getpixel((10, 10)) == (127, 127, 127)
    # Transparent corner inside the scaled 2048x1024 box must be white (255, 255, 255), NOT black
    assert padded.getpixel((10, 600)) == (255, 255, 255)

    arr = image_to_mlx(padded, dtype=mx.float32)
    assert arr.shape == (1, 2048, 2048, 3)
    # Gray 127 -> (127/255 - 0.5)/0.5 = -0.00392157
    assert abs(float(arr[0, 10, 10, 0]) - ((127.0 / 255.0 - 0.5) / 0.5)) < 1e-5


def test_extract_svg_validation() -> None:
    valid_raw = "Here is SVG:\n<svg viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\"/></svg><｜end▁of▁sentence｜>"
    svg = extract_svg(valid_raw)
    assert svg.startswith("<svg") and svg.endswith("</svg>")

    from xml.etree import ElementTree

    with pytest.raises(ElementTree.ParseError):
        extract_svg("<svg><rect></svg>")

    with pytest.raises(ValueError):
        extract_svg("no svg tags here")


def test_interpolation_parity_against_pytorch() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    rng = np.random.default_rng(123)
    x_np = rng.standard_normal((1, 64, 64, 64), dtype=np.float32)
    pt_out = (
        F.interpolate(torch.from_numpy(x_np).permute(0, 3, 1, 2), size=(128, 128), mode="bicubic", antialias=True, align_corners=False)
        .permute(0, 2, 3, 1)
        .numpy()
    )
    mlx_out = np.asarray(bicubic_resize_nhwc(mx.array(x_np), 128, 128, antialias=True))
    assert np.max(np.abs(mlx_out - pt_out)) < 1e-5

    r_np = rng.standard_normal((127, 64), dtype=np.float32)
    pt_r = (
        F.interpolate(torch.from_numpy(r_np).reshape(1, 127, 64).permute(0, 2, 1), size=255, mode="linear")
        .reshape(64, 255)
        .permute(1, 0)
        .numpy()
    )
    mlx_r = np.asarray(linear_interpolate_1d(mx.array(r_np), 255))
    assert np.max(np.abs(mlx_r - pt_r)) < 1e-5


def test_prompt_tokenization_and_tiny_quantization_forward() -> None:
    """Test config parsing, prompt mask layout, and bf16/8-bit/4-bit forward pass on a tiny model."""
    from mlx_unlimited_svg.config import CLIPConfig, LanguageConfig, ProjectorConfig, SAMConfig
    from mlx_unlimited_svg.model import apply_quantization

    cfg_path = REPO_ROOT / "upstream_ref" / "hf_config.json"
    if cfg_path.exists():
        cfg = UnlimitedSVGConfig.from_dict(json.loads(cfg_path.read_text()))
        assert cfg.language.n_routed_experts == 64
        assert cfg.language.num_experts_per_tok == 6
        assert cfg.language.n_shared_experts == 2
        assert cfg.language.first_k_dense_replace == 1
        assert cfg.language.use_mla is False

    tiny_cfg = UnlimitedSVGConfig(
        sam=SAMConfig(
            img_size=128,
            patch_size=16,
            embed_dim=64,
            depth=2,
            num_heads=4,
            out_chans=64,
            window_size=4,
            global_attn_indexes=(1,),
            downsample_channels=(64, 128),
        ),
        clip=CLIPConfig(
            image_size=64,
            patch_size=16,
            hidden_size=128,
            num_layers=2,
            num_heads=4,
            intermediate_size=256,
        ),
        projector=ProjectorConfig(input_dim=256, n_embed=128),
        language=LanguageConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            n_shared_experts=1,
            n_routed_experts=8,
            num_experts_per_tok=2,
            first_k_dense_replace=1,
        ),
        image_size=128,
    )

    tiny_img = mx.zeros((1, 128, 128, 3), dtype=mx.bfloat16)
    for quant_bits in (None, 8, 4):
        m = UnlimitedSVGMLX(tiny_cfg)
        if quant_bits is not None:
            apply_quantization(m, bits=quant_bits, group_size=64, quantize_vision=False, quantize_embeddings=True)
        vis = m.encode_image(tiny_img)
        # 128/16=8 -> net_2/net_3 -> 2x2 grid -> (2*2) + 2 newlines + 1 sep = 7 tokens
        assert vis.shape == (7, 128)
        prompt_ids = mx.array([[0] + [128] * 7 + [5, 6]], dtype=mx.int32)
        mask = np.array([False] + [True] * 7 + [False, False], dtype=bool)
        embeds = m.model.build_inputs_embeds(prompt_ids, mask, vis)
        cache = m.make_cache()
        logits = m(inputs_embeds=embeds, cache=cache)
        mx.eval(logits)
        assert logits.shape == (1, 10, 256)
        next_tok = mx.argmax(logits[:, -1, :], axis=-1)
        step_logits = m(input_ids=next_tok[:, None], cache=cache)
        mx.eval(step_logits)
        assert step_logits.shape == (1, 1, 256)
        assert cache[0].offset == 11

    # Check tokenizer if cached
    snap = _resolve_cached_snapshot()
    if snap is not None:
        from mlx_unlimited_svg.preprocess import load_tokenizer

        tok = load_tokenizer(snap)
        ids, mask, n_vis = tokenize_multimodal_prompt(tok, prompt=DEFAULT_PROMPT)
        assert n_vis == 1057
        assert ids[0] == 0
        assert sum(mask) == 1057
        assert all(i == IMAGE_TOKEN_ID for i, m in zip(ids, mask) if m)


def test_switch_glu_sorted_vs_unsorted_and_quantized() -> None:
    """Verify SwitchGLU sorted prefill branch matches unsorted gather_mm/gather_qmm exactly."""
    import mlx.nn as nn
    from mlx_unlimited_svg.language import SwitchGLU

    mx.random.seed(7)
    glu = SwitchGLU(input_dims=128, hidden_dims=256, num_experts=16)
    glu.gate_proj.weight = mx.random.normal((16, 256, 128)).astype(mx.bfloat16) * 0.05
    glu.up_proj.weight = mx.random.normal((16, 256, 128)).astype(mx.bfloat16) * 0.05
    glu.down_proj.weight = mx.random.normal((16, 128, 256)).astype(mx.bfloat16) * 0.05

    x_large = mx.random.normal((72, 128)).astype(mx.bfloat16)
    idx_large = mx.random.randint(0, 16, shape=(72, 4), dtype=mx.uint32)

    # Sorted path (N >= 64) vs chunked unsorted path (N < 64)
    out_sorted = glu(x_large, idx_large)
    out_unsorted = mx.concatenate([glu(x_large[:36], idx_large[:36]), glu(x_large[36:], idx_large[36:])], axis=0)
    mx.eval(out_sorted, out_unsorted)
    diff = float(mx.max(mx.abs(out_sorted.astype(mx.float32) - out_unsorted.astype(mx.float32))).item())
    assert diff < 1e-3, f"Sorted vs unsorted SwitchGLU diff too large: {diff}"

    # Verify quantized 4-bit path matches between sorted and unsorted within 1-2 bf16 ULPs
    nn.quantize(glu, group_size=64, bits=4)
    q_sorted = glu(x_large, idx_large)
    q_unsorted = mx.concatenate([glu(x_large[:36], idx_large[:36]), glu(x_large[36:], idx_large[36:])], axis=0)
    mx.eval(q_sorted, q_unsorted)
    q_diff = float(mx.max(mx.abs(q_sorted.astype(mx.float32) - q_unsorted.astype(mx.float32))).item())
    assert q_diff < 5e-3, f"Quantized sorted vs unsorted SwitchGLU diff too large: {q_diff}"


def test_quantize_and_save_roundtrip_tiny(tmp_path: Path) -> None:
    """Verify quantize_and_save writes valid compact MLX safetensors and reloads cleanly."""
    from mlx.utils import tree_flatten
    from mlx_unlimited_svg.config import CLIPConfig, LanguageConfig, ProjectorConfig, SAMConfig

    tiny_dir = tmp_path / "tiny_bf16"
    tiny_dir.mkdir()
    cfg_dict = {
        "language_config": {
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "moe_intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "n_shared_experts": 1,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "use_mla": False,
        },
        "projector_config": {"input_dim": 256, "n_embed": 128, "projector_type": "linear"},
        "vision_config": {
            "image_size": 128,
            "width": {
                "sam_vit_b": {
                    "width": 64,
                    "layers": 2,
                    "heads": 4,
                    "out_chans": 64,
                    "window_size": 4,
                    "global_attn_indexes": [1],
                    "downsample_channels": [64, 128],
                },
                "clip-l-14-224": {"image_size": 64, "patch_size": 16, "width": 128, "layers": 2, "heads": 4},
            },
        },
    }
    (tiny_dir / "config.json").write_text(json.dumps(cfg_dict))
    # Copy tokenizer.json from HF cache if present, else construct minimal ByteLevel tokenizer
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    tok = Tokenizer(WordLevel(vocab={"<｜begin▁of▁sentence｜>": 0, "<｜end▁of▁sentence｜>": 1, "SVG:": 2}, unk_token="<｜end▁of▁sentence｜>"))
    tok.save(str(tiny_dir / "tokenizer.json"))

    tiny_cfg = UnlimitedSVGConfig.from_pretrained(tiny_dir)
    tiny_cfg.sam.out_chans = 64
    tiny_cfg.sam.window_size = 4
    m = UnlimitedSVGMLX(tiny_cfg)
    mx.save_safetensors(str(tiny_dir / "model.safetensors"), dict(tree_flatten(m.parameters())))

    q4_dir = tmp_path / "tiny_q4"
    quantize_and_save(tiny_dir, q4_dir, bits=4, group_size=64)
    q_cfg = json.loads((q4_dir / "config.json").read_text())
    assert q_cfg["quantization"]["bits"] == 4
    reloaded, _, _, _ = load_model(q4_dir, quant="4-bit")
    out = reloaded(input_ids=mx.array([[0, 2]], dtype=mx.int32))
    mx.eval(out)
    assert out.shape == (1, 2, 256)


@pytest.mark.skipif(_resolve_cached_snapshot() is None, reason="baidu/Unlimited-SVG snapshot not cached yet")
def test_real_model_parity_quantization_and_generation(tmp_path: Path) -> None:
    """Verify real snapshot encoder/decoder quantization paths, compact reload, and XML-valid SVG generation."""
    snap = _resolve_cached_snapshot()
    assert snap is not None

    test_img = tmp_path / "circle.png"
    im = Image.new("RGB", (512, 512), (255, 255, 255))
    from PIL import ImageDraw

    d = ImageDraw.Draw(im)
    d.ellipse((100, 100, 412, 412), fill=(37, 99, 235), outline=(15, 23, 42), width=8)
    im.save(test_img)

    # 1. Verify bf16 vs 8-bit vs 4-bit-mixed vs 4-bit step-0 logits similarity on real weights
    padded = prepare_image(test_img, size=2048)
    px = image_to_mlx(padded, dtype=mx.bfloat16)

    bf16_m, tok, _, _ = load_model(snap, quant="bf16")
    ids, mask, n_vis = tokenize_multimodal_prompt(tok, prompt=DEFAULT_PROMPT)
    assert n_vis == 1057
    mx_ids = mx.array([ids], dtype=mx.int32)
    mask_np = np.asarray(mask, dtype=bool)
    vis = bf16_m.encode_image(px)
    emb = bf16_m.model.build_inputs_embeds(mx_ids, mask_np, vis)
    bf16_logits = np.asarray(bf16_m(inputs_embeds=emb)[:, -1, :].astype(mx.float32))[0]
    bf16_top1 = int(np.argmax(bf16_logits))
    del bf16_m
    mx.clear_cache()

    for qmode, min_cos in (("8-bit", 0.99), ("4-bit-mixed", 0.75), ("4-bit", 0.75)):
        qm, _, _, _ = load_model(snap, quant=qmode)
        q_emb = qm.model.build_inputs_embeds(mx_ids, mask_np, vis)
        q_logits = np.asarray(qm(inputs_embeds=q_emb)[:, -1, :].astype(mx.float32))[0]
        cos = float(np.dot(bf16_logits, q_logits) / (np.linalg.norm(bf16_logits) * np.linalg.norm(q_logits) + 1e-12))
        assert cos > min_cos, f"{qmode} cosine_sim={cos:.4f} <= {min_cos}"
        assert int(np.argmax(q_logits)) == bf16_top1
        del qm
        mx.clear_cache()

    # 2. Verify compact 4-bit checkpoint reload & end-to-end XML-valid SVG generation
    exported_4bit = REPO_ROOT / "models" / "Unlimited-SVG-MLX-4bit"
    created_tmp = False
    if not (exported_4bit / "model.safetensors").exists():
        exported_4bit = tmp_path / "mlx_4bit"
        quantize_and_save(snap, exported_4bit, bits=4, group_size=64)
        created_tmp = True

    try:
        q4_model, q4_tok, _, _ = load_model(exported_4bit, quant="4-bit")
        res = generate_svg(q4_model, q4_tok, test_img, max_new_tokens=4096, temperature=0.0, quant_label="4-bit")
        assert res.xml_valid, f"Invalid SVG output: {res.raw_text[:300]}"
        assert res.svg is not None and "<svg" in res.svg and "</svg>" in res.svg
        assert res.stats.visual_tokens == 1057
    finally:
        if created_tmp and exported_4bit.exists():
            import shutil

            shutil.rmtree(exported_4bit, ignore_errors=True)
