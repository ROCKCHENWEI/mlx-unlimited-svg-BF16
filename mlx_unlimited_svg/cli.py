"""CLI entrypoint for pure MLX Unlimited-SVG inference and quantization export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .model import generate_svg, load_model, quantize_and_save
from .preprocess import DEFAULT_PROMPT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unlimited-SVG pure Apple Silicon MLX inference CLI")
    parser.add_argument("--image", type=str, help="Input image path")
    parser.add_argument("--model", type=str, default="baidu/Unlimited-SVG", help="HF model id or local directory")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Prompt string")
    parser.add_argument(
        "--quant",
        type=str,
        default="bf16",
        choices=["bf16", "8bit", "8-bit", "4bit", "4-bit", "4bit-mixed", "4-bit-mixed"],
    )
    parser.add_argument("--group-size", type=int, default=64, help="MLX quantization group size")
    parser.add_argument("--quantize-vision", action="store_true", help="Also quantize vision tower linear layers")
    parser.add_argument(
        "--quantize-embeddings",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override whether embed_tokens/lm_head are quantized (defaults: True for 8-bit, False for 4-bit)",
    )
    parser.add_argument("--max-tokens", type=int, default=30000, help="Maximum generated tokens")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling top-p")
    parser.add_argument("--output-svg", type=str, default="output.svg", help="Output SVG file path")
    parser.add_argument("--output-txt", type=str, default="output.txt", help="Raw text output path")
    parser.add_argument("--stream", action="store_true", help="Stream generated tokens to stdout")
    parser.add_argument("--save-quantized", type=str, default=None, help="Optional directory to export quantized model")
    parser.add_argument("--stats-json", type=str, default=None, help="Optional JSON path to save benchmark stats")
    args = parser.parse_args(argv)

    if args.save_quantized:
        norm = args.quant.lower().replace("-", "").replace("_", "")
        if norm not in ("4bit", "8bit", "4bitmixed"):
            print("Error: --save-quantized requires --quant 4-bit, 8-bit, or 4-bit-mixed", file=sys.stderr)
            return 2
        bits = 8 if norm == "8bit" else 4
        out_dir = quantize_and_save(
            args.model,
            args.save_quantized,
            bits=bits,
            group_size=args.group_size,
            quantize_vision=args.quantize_vision,
            quantize_embeddings=args.quantize_embeddings,
            mixed_4bit=(norm == "4bitmixed"),
        )
        print(f"Saved quantized {args.quant} MLX model to {out_dir}")
        if not args.image:
            return 0

    if not args.image:
        parser.error("--image is required unless only --save-quantized is requested.")

    model, tokenizer, _, _ = load_model(
        args.model,
        quant=args.quant,
        group_size=args.group_size,
        quantize_vision=args.quantize_vision,
        quantize_embeddings=args.quantize_embeddings,
    )

    on_token = (lambda tok: print(tok, end="", flush=True)) if args.stream else None
    result = generate_svg(
        model=model,
        tokenizer=tokenizer,
        image=args.image,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        quant_label=args.quant,
        on_token=on_token,
    )
    if args.stream:
        print()

    Path(args.output_txt).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_txt).write_text(result.raw_text, encoding="utf-8")

    if result.svg is not None:
        Path(args.output_svg).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_svg).write_text(result.svg, encoding="utf-8")

    s = result.stats
    summary = {
        "quantization": s.quantization,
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
        "xml_valid": result.xml_valid,
    }
    print(json.dumps(summary, indent=2))
    if args.stats_json:
        Path(args.stats_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.stats_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not result.xml_valid:
        print(f"Warning: incomplete or invalid SVG. Raw output saved to {args.output_txt}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
