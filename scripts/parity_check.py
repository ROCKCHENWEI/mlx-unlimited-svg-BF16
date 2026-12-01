"""Verify exact numerical parity between PyTorch reference and pure MLX Unlimited-SVG."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
from torchvision import transforms
from transformers import AutoModel, AutoTokenizer

from mlx_unlimited_svg.model import load_model
from mlx_unlimited_svg.preprocess import (
    DEFAULT_PROMPT,
    flatten_alpha,
    image_to_mlx,
    prepare_image,
    tokenize_multimodal_prompt,
)
from mlx_unlimited_svg.vision import bicubic_resize_nhwc, linear_interpolate_1d


def _metrics(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    a_f = a.astype(np.float64).ravel()
    b_f = b.astype(np.float64).ravel()
    diff = np.abs(a_f - b_f)
    denom = (np.linalg.norm(a_f) * np.linalg.norm(b_f)) + 1e-12
    cos = float(np.dot(a_f, b_f) / denom)
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "rmse": float(np.sqrt(np.mean((a_f - b_f) ** 2))),
        "cosine_sim": cos,
    }


def _load_pt_model(model_dir: Path, dtype: torch.dtype = torch.bfloat16):
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    options = {"low_cpu_mem_usage": True}
    weights = sorted(model_dir.glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            metadata = shard.metadata()
        if metadata is None:
            options = {"low_cpu_mem_usage": False, "state_dict": load_file(str(weights[0]))}
    pt_model = (
        AutoModel.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=dtype,
            attn_implementation="eager",
            **options,
        )
        .eval()
    )
    return pt_model, tokenizer


def run_parity(image_path: Path, model_id_or_path: str = "baidu/Unlimited-SVG", check_mps: bool = False) -> Dict:
    results: Dict = {}

    # 1. Interpolation micro-parity
    rng = np.random.default_rng(42)
    pos_np = rng.standard_normal((1, 64, 64, 768), dtype=np.float32)
    pt_pos = torch.from_numpy(pos_np).permute(0, 3, 1, 2)
    pt_bic = F.interpolate(pt_pos, size=(128, 128), mode="bicubic", antialias=True, align_corners=False)
    pt_bic_nhwc = pt_bic.permute(0, 2, 3, 1).numpy()
    mlx_bic = np.asarray(bicubic_resize_nhwc(mx.array(pos_np), 128, 128, antialias=True))
    results["bicubic_64_to_128"] = _metrics(mlx_bic, pt_bic_nhwc)

    rel_np = rng.standard_normal((127, 64), dtype=np.float32)
    pt_rel = F.interpolate(
        torch.from_numpy(rel_np).reshape(1, 127, 64).permute(0, 2, 1),
        size=255,
        mode="linear",
    ).reshape(64, 255).permute(1, 0).numpy()
    mlx_rel = np.asarray(linear_interpolate_1d(mx.array(rel_np), 255))
    results["linear_127_to_255"] = _metrics(mlx_rel, pt_rel)

    # 2. Load MLX bf16 first (resolves HF snapshot cleanly)
    mlx_model, mlx_tok, cfg, model_dir = load_model(model_id_or_path, quant="bf16")

    # 3. Preprocessing & Tokenizer parity
    pil_padded_mlx = prepare_image(image_path, size=2048)
    with Image.open(image_path) as im:
        pil_padded_pt = ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(im)),
            (2048, 2048),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        )
    assert np.array_equal(np.asarray(pil_padded_mlx), np.asarray(pil_padded_pt)), "PIL padding mismatch!"

    pt_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    pt_img_bf16 = pt_transform(pil_padded_pt).unsqueeze(0).to(torch.bfloat16)  # (1, 3, 2048, 2048)
    mlx_img_bf16 = image_to_mlx(pil_padded_mlx, dtype=mx.bfloat16)  # (1, 2048, 2048, 3)

    pt_img_nhwc = pt_img_bf16.permute(0, 2, 3, 1).float().numpy()
    mlx_img_np = np.asarray(mlx_img_bf16.astype(mx.float32))
    results["preprocess_bf16"] = _metrics(mlx_img_np, pt_img_nhwc)

    # 4. Load PyTorch CPU bf16 reference
    pt_model, pt_tok = _load_pt_model(model_dir, dtype=torch.bfloat16)

    pt_suffix_ids = pt_tok.encode(" SVG:", add_special_tokens=False)
    mlx_prompt_ids, mlx_mask, n_vis = tokenize_multimodal_prompt(mlx_tok, prompt=DEFAULT_PROMPT)
    expected_pt_ids = [0] + [128815] * n_vis + pt_suffix_ids
    results["tokenizer_ids_exact_match"] = mlx_prompt_ids == expected_pt_ids
    results["num_visual_tokens"] = n_vis

    # 5. DeepEncoder parity (SAM -> CLIP -> Projector -> 1057 visual tokens)
    with torch.no_grad():
        pt_sam = pt_model.model.sam_model(pt_img_bf16)  # (1, 1024, 32, 32)
        pt_clip = pt_model.model.vision_model(pt_img_bf16, pt_sam)  # (1, 1025, 1024)
        pt_fused = torch.cat((pt_clip[:, 1:], pt_sam.flatten(2).permute(0, 2, 1)), dim=-1)
        pt_proj = pt_model.model.projector(pt_fused)  # (1, 1024, 1280)
        h = w = 32
        pt_vis = pt_proj.view(h, w, 1280)
        pt_vis = torch.cat([pt_vis, pt_model.model.image_newline[None, None, :].expand(h, 1, 1280)], dim=1).view(-1, 1280)
        pt_vis = torch.cat([pt_vis, pt_model.model.view_seperator[None, :]], dim=0)  # (1057, 1280)

    mlx_sam = mlx_model.model.sam_model(mlx_img_bf16)  # (1, 32, 32, 1024)
    mlx_clip = mlx_model.model.vision_model(mlx_img_bf16, mlx_sam)  # (1, 1025, 1024)
    mlx_vis = mlx_model.encode_image(mlx_img_bf16)
    mx.eval(mlx_sam, mlx_clip, mlx_vis)

    results["sam_output"] = _metrics(
        np.asarray(mlx_sam.astype(mx.float32)),
        pt_sam.permute(0, 2, 3, 1).float().numpy(),
    )
    results["clip_output"] = _metrics(
        np.asarray(mlx_clip.astype(mx.float32)),
        pt_clip.float().numpy(),
    )
    results["deepencoder_1057_tokens"] = _metrics(
        np.asarray(mlx_vis.astype(mx.float32)),
        pt_vis.float().numpy(),
    )

    # 6. Step-0 LM logits parity (bf16)
    with torch.no_grad():
        pt_ids = torch.tensor([expected_pt_ids], dtype=torch.long)
        pt_embeds = pt_model.model.embed_tokens(pt_ids)
        pt_mask = torch.tensor([mlx_mask], dtype=torch.bool)
        pt_embeds[0].masked_scatter_(pt_mask[0].unsqueeze(-1), pt_vis)
        # Full forward via DeepseekV2Model.forward (builds 4D causal mask properly)
        pt_lm_out = super(type(pt_model.model), pt_model.model).forward(
            input_ids=None,
            inputs_embeds=pt_embeds,
            use_cache=False,
        )
        pt_logits = pt_model.lm_head(pt_lm_out[0]).float()[:, -1, :].numpy()[0]

    mx_ids = mx.array([mlx_prompt_ids], dtype=mx.int32)
    mx_embeds = mlx_model.model.build_inputs_embeds(mx_ids, np.asarray(mlx_mask, dtype=bool), mlx_vis)
    mx_logits = mlx_model(inputs_embeds=mx_embeds)[:, -1, :].astype(mx.float32)
    mx.eval(mx_logits)
    mx_logits_np = np.asarray(mx_logits)[0]

    pt_top1 = int(np.argmax(pt_logits))
    mx_top1 = int(np.argmax(mx_logits_np))
    pt_top5 = set(np.argsort(pt_logits)[-5:].tolist())
    mx_top5 = set(np.argsort(mx_logits_np)[-5:].tolist())

    results["lm_step0_logits_bf16"] = {
        **_metrics(mx_logits_np, pt_logits),
        "pt_top1_id": pt_top1,
        "mlx_top1_id": mx_top1,
        "pt_top1_token": pt_tok.decode([pt_top1]),
        "mlx_top1_token": mlx_tok.decode([mx_top1]),
        "top1_match": pt_top1 == mx_top1,
        "top5_overlap": len(pt_top5 & mx_top5),
    }

    # Optional MPS sanity check on PyTorch 2048x2048
    if check_mps and torch.backends.mps.is_available():
        try:
            pt_model_mps = pt_model.to("mps")
            with torch.no_grad():
                mps_sam = pt_model_mps.model.sam_model(pt_img_bf16.to("mps"))
                torch.mps.synchronize()
            results["pytorch_mps_2048_status"] = "ok"
            results["pytorch_mps_vs_cpu_sam"] = _metrics(
                mps_sam.cpu().permute(0, 2, 3, 1).float().numpy(),
                pt_sam.permute(0, 2, 3, 1).float().numpy(),
            )
            pt_model_mps.to("cpu")
            torch.mps.empty_cache()
        except Exception as exc:
            results["pytorch_mps_2048_status"] = f"error: {type(exc).__name__}: {exc}"

    # Free PyTorch model before testing 8-bit & 4-bit MLX parity
    del pt_model
    mx.clear_cache()

    for qname in ("8-bit", "4-bit", "4-bit-mixed"):
        q_model, _, _, _ = load_model(str(model_dir), quant=qname)
        q_vis = q_model.encode_image(mlx_img_bf16)
        q_embeds = q_model.model.build_inputs_embeds(mx_ids, np.asarray(mlx_mask, dtype=bool), q_vis)
        q_logits = q_model(inputs_embeds=q_embeds)[:, -1, :].astype(mx.float32)
        mx.eval(q_logits)
        q_logits_np = np.asarray(q_logits)[0]
        q_top1 = int(np.argmax(q_logits_np))
        q_top5 = set(np.argsort(q_logits_np)[-5:].tolist())
        results[f"lm_step0_logits_{qname}"] = {
            **_metrics(q_logits_np, pt_logits),
            "top1_id": q_top1,
            "top1_token": mlx_tok.decode([q_top1]),
            "top1_match_vs_pt": q_top1 == pt_top1,
            "top1_match_vs_bf16": q_top1 == mx_top1,
            "top5_overlap_vs_pt": len(q_top5 & pt_top5),
        }
        del q_model
        mx.clear_cache()

    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default="/Users/vanch/mlx-unlimited-svg/test_images/01_geometric_logo.png")
    parser.add_argument("--model", type=str, default="baidu/Unlimited-SVG")
    parser.add_argument("--check-mps", action="store_true")
    parser.add_argument("--out-json", type=str, default="/Users/vanch/mlx-unlimited-svg/outputs/parity_report.json")
    args = parser.parse_args()

    res = run_parity(Path(args.image), model_id_or_path=args.model, check_mps=args.check_mps)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
