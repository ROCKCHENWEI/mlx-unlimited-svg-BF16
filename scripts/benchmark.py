"""Subprocess-isolated benchmark runner for Unlimited-SVG across MLX (bf16/8-bit/4-bit) and PyTorch."""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _worker_mlx(args: argparse.Namespace) -> None:
    import mlx.core as mx
    from mlx_unlimited_svg.model import generate_svg, load_model
    from scripts.render_svg import render_svg_to_png

    model, tokenizer, _, _ = load_model(args.model, quant=args.quant)
    images = [Path(p) for p in args.images]
    out_dir = Path(args.out_dir) / args.quant.replace("-", "")
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: List[Dict] = []
    # Warmup small vision/LM compile with the first image (up to 64 tokens)
    if not args.no_warmup and images:
        _ = generate_svg(model, tokenizer, images[0], max_new_tokens=32, temperature=0.0, quant_label=args.quant)
        mx.clear_cache()

    for img_path in images:
        stem = img_path.stem
        res = generate_svg(
            model=model,
            tokenizer=tokenizer,
            image=img_path,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            quant_label=args.quant,
        )
        txt_p = out_dir / f"{stem}.txt"
        svg_p = out_dir / f"{stem}.svg"
        png_p = out_dir / f"{stem}.png"
        txt_p.write_text(res.raw_text, encoding="utf-8")
        rendered = False
        if res.svg is not None:
            svg_p.write_text(res.svg, encoding="utf-8")
            try:
                render_svg_to_png(svg_p, png_p, size=1024)
                rendered = png_p.exists()
            except Exception as exc:
                print(f"Render failed for {svg_p}: {exc}", file=sys.stderr)

        s = res.stats
        rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # macOS bytes
        runs.append(
            {
                "image": img_path.name,
                "quant": args.quant,
                "prompt_tokens": s.prompt_tokens,
                "visual_tokens": s.visual_tokens,
                "generated_tokens": s.generated_tokens,
                "vision_sec": round(s.vision_sec, 4),
                "prefill_sec": round(s.prefill_sec, 4),
                "ttft_sec": round(s.ttft_sec, 4),
                "decode_sec": round(s.decode_sec, 4),
                "total_sec": round(s.total_sec, 4),
                "prefill_tok_per_sec": round(s.prefill_tok_per_sec, 2),
                "decode_tok_per_sec": round(s.decode_tok_per_sec, 2),
                "peak_mlx_gb": round(s.peak_mlx_bytes / (1024 ** 3), 3),
                "peak_rss_gb": round(rss_bytes / (1024 ** 3), 3),
                "xml_valid": res.xml_valid,
                "svg_bytes": len(res.svg.encode("utf-8")) if res.svg else 0,
                "svg_path": str(svg_p) if res.svg else None,
                "png_path": str(png_p) if rendered else None,
            }
        )

    out_json = out_dir / "bench.json"
    out_json.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    print(json.dumps(runs, indent=2))


def _worker_pytorch(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image, ImageOps
    from safetensors import safe_open
    from safetensors.torch import load_file
    from torchvision import transforms
    from transformers import AutoModel, AutoTokenizer

    from mlx_unlimited_svg.preprocess import flatten_alpha

    model_dir = Path(args.model) if Path(args.model).exists() else Path(snapshot_download(args.model))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    options = {"low_cpu_mem_usage": True}
    weights = sorted(model_dir.glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            metadata = shard.metadata()
        if metadata is None:
            options = {"low_cpu_mem_usage": False, "state_dict": load_file(str(weights[0]))}

    device = args.device
    pt_model = (
        AutoModel.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            **options,
        )
        .eval()
        .to(device)
    )

    def sync():
        if device == "mps":
            torch.mps.synchronize()

    img_path = Path(args.images[0])
    with Image.open(img_path) as im:
        padded = ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(im)),
            (2048, 2048),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        )
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    pt_img = tf(padded).unsqueeze(0).to(torch.bfloat16).to(device)

    suffix_ids = tokenizer.encode(" SVG:", add_special_tokens=False)
    prompt_ids = [0] + [128815] * 1057 + suffix_ids
    mask = [False] + [True] * 1057 + [False] * len(suffix_ids)
    pt_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    pt_mask = torch.tensor([mask], dtype=torch.bool, device=device)

    try:
        with torch.inference_mode():
            t0 = time.perf_counter()
            sam_f = pt_model.model.sam_model(pt_img)
            clip_f = pt_model.model.vision_model(pt_img, sam_f)
            fused = torch.cat((clip_f[:, 1:], sam_f.flatten(2).permute(0, 2, 1)), dim=-1)
            proj = pt_model.model.projector(fused)
            vis = proj.view(32, 32, 1280)
            vis = torch.cat([vis, pt_model.model.image_newline[None, None, :].expand(32, 1, 1280)], dim=1).view(-1, 1280)
            vis = torch.cat([vis, pt_model.model.view_seperator[None, :]], dim=0)
            sync()
            t_vision = time.perf_counter()

            embeds = pt_model.model.embed_tokens(pt_ids)
            embeds[0].masked_scatter_(pt_mask[0].unsqueeze(-1), vis)

            t_prefill_start = time.perf_counter()
            out = super(type(pt_model.model), pt_model.model).forward(
                input_ids=None,
                inputs_embeds=embeds,
                use_cache=True,
            )
            logits = pt_model.lm_head(out.last_hidden_state[:, -1:, :])
            next_tok = logits.argmax(dim=-1)
            past = out.past_key_values
            sync()
            t_first = time.perf_counter()

            # Short decode probe (e.g. 32 tokens)
            n_probe = min(32, args.max_tokens)
            t_dec_start = time.perf_counter()
            cur = next_tok
            for _ in range(1, n_probe):
                step_out = super(type(pt_model.model), pt_model.model).forward(
                    input_ids=cur,
                    past_key_values=past,
                    use_cache=True,
                )
                past = step_out.past_key_values
                cur = pt_model.lm_head(step_out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
            sync()
            t_end = time.perf_counter()

        rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        res = {
            "backend": f"pytorch_{device}_bf16",
            "status": "ok",
            "prompt_tokens": len(prompt_ids),
            "decode_probe_tokens": n_probe,
            "vision_sec": round(t_vision - t0, 4),
            "prefill_sec": round(t_first - t_prefill_start, 4),
            "ttft_sec": round(t_first - t0, 4),
            "prefill_tok_per_sec": round(len(prompt_ids) / max(t_first - t_prefill_start, 1e-9), 2),
            "decode_tok_per_sec": round(max(1, n_probe - 1) / max(t_end - t_dec_start, 1e-9), 2),
            "peak_rss_gb": round(rss_bytes / (1024 ** 3), 3),
        }
    except Exception as exc:
        res = {
            "backend": f"pytorch_{device}_bf16",
            "status": f"error: {type(exc).__name__}: {exc}",
        }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"bench_pytorch_{device}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["mlx", "pytorch"], default=None)
    parser.add_argument("--model", type=str, default="baidu/Unlimited-SVG")
    parser.add_argument("--quant", type=str, default="bf16")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out-dir", type=str, default="/Users/vanch/mlx-unlimited-svg/outputs")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--include-pytorch", action="store_true")
    parser.add_argument("images", nargs="*")
    args = parser.parse_args()

    if args.worker == "mlx":
        _worker_mlx(args)
        return 0
    if args.worker == "pytorch":
        _worker_pytorch(args)
        return 0

    if not args.images:
        args.images = [
            "/Users/vanch/mlx-unlimited-svg/test_images/01_geometric_logo.png",
            "/Users/vanch/mlx-unlimited-svg/test_images/02_architecture_diagram.png",
            "/Users/vanch/mlx-unlimited-svg/test_images/03_scenic_badge.png",
            "/Users/vanch/mlx-unlimited-svg/test_images/04_dense_chart.png",
            "/Users/vanch/mlx-unlimited-svg/test_images/05_system_dashboard.png",
        ]

    summary = {"mlx": {}, "pytorch": {}}
    for q in ("bf16", "8-bit", "4-bit", "4-bit-mixed"):
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "mlx",
            "--model",
            args.model,
            "--quant",
            q,
            "--max-tokens",
            str(args.max_tokens),
            "--temperature",
            str(args.temperature),
            "--out-dir",
            args.out_dir,
            *args.images,
        ]
        print(f"=== Running MLX {q} benchmark ===", flush=True)
        proc = subprocess.run(cmd, text=True, capture_output=True)
        if proc.returncode != 0:
            print(proc.stdout, flush=True)
            print(proc.stderr, file=sys.stderr, flush=True)
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        print(proc.stdout, flush=True)
        summary["mlx"][q] = json.loads((Path(args.out_dir) / q.replace("-", "") / "bench.json").read_text())

    if args.include_pytorch:
        for dev in ("cpu", "mps"):
            cmd = [
                sys.executable,
                __file__,
                "--worker",
                "pytorch",
                "--model",
                args.model,
                "--device",
                dev,
                "--max-tokens",
                "32",
                "--out-dir",
                args.out_dir,
                args.images[0],
            ]
            print(f"=== Running PyTorch {dev} baseline ===", flush=True)
            proc = subprocess.run(cmd, text=True, capture_output=True)
            print(proc.stdout, flush=True)
            if proc.stderr:
                print(proc.stderr, file=sys.stderr, flush=True)
            p_json = Path(args.out_dir) / f"bench_pytorch_{dev}.json"
            if p_json.exists():
                summary["pytorch"][dev] = json.loads(p_json.read_text())
    else:
        for dev in ("cpu", "mps"):
            p_json = Path(args.out_dir) / f"bench_pytorch_{dev}.json"
            if p_json.exists():
                summary["pytorch"][dev] = json.loads(p_json.read_text())

    summary_path = Path(args.out_dir) / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
