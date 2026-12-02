"""[INPUT] 本地官方模型、图片、解码参数与输出路径。
[OUTPUT] 原始文本、运行统计及验证后的 SVG。
[POS] 本地 BF16 命令行入口，成品最后提交。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import sys
from tempfile import NamedTemporaryFile
import time

from PIL import Image

from .checkpoint import DEFAULT_DIR, UPSTREAM_COMMIT
from .model import generate_svg, load_model
from .preprocess import DEFAULT_PROMPT


def publish(path: Path, text: str) -> None:
    """在同一目录写完并同步，再用硬链接原子创建最终名称。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(text.encode("utf-8"))
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(staged, path)
        finally:
            staged.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unlimited-SVG 官方 BF16 本地 MLX 推理")
    parser.add_argument("--model", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--quant", choices=["bf16"], default="bf16")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", "--max-new-tokens", type=int, default=30000)
    parser.add_argument("--output-svg", type=Path, default=Path("output.svg"))
    parser.add_argument("--output-txt", type=Path, default=Path("output.txt"))
    parser.add_argument("--stats-json", type=Path, default=Path("stats.json"))
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args(argv)
    outputs = [p.resolve() for p in (args.output_svg, args.output_txt, args.stats_json)]
    if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
        parser.error("三个输出路径必须独立且尚未使用")
    cancelled = False

    def cancel(signum, frame):
        nonlocal cancelled
        cancelled = True

    old_int = signal.signal(signal.SIGINT, cancel)
    old_term = signal.signal(signal.SIGTERM, cancel)
    try:
        # 模型身份从实际加载结果取得。输入摘要和原始文本便于离线复核。
        image_bytes = args.image.read_bytes()
        image_digest = hashlib.sha256(image_bytes).hexdigest()
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.load()
            input_image = image.copy()
        load_start = time.perf_counter()
        model, tokenizer, _, _ = load_model(args.model, quant=args.quant)
        load_seconds = time.perf_counter() - load_start
        result = generate_svg(
            model, tokenizer, input_image, prompt=args.prompt, temperature=args.temperature,
            top_p=args.top_p, max_new_tokens=args.max_tokens, cancel_requested=lambda: cancelled,
            on_token=(lambda t: print(t, end="", flush=True, file=sys.stderr)) if args.stream else None,
        )
        stats = asdict(result.stats)
        stats.update({"load_seconds": load_seconds, "input_sha256": image_digest,
                      "input_path": str(args.image.resolve()), "prompt": args.prompt,
                      "temperature": args.temperature, "top_p": args.top_p, "xml_valid": result.xml_valid,
                      "validation_error": result.validation_error,
                      "upstream_runtime_commit": UPSTREAM_COMMIT,
                      "peak_mlx_gib": result.stats.peak_mlx_bytes / 2**30,
                      "raw_sha256": hashlib.sha256(result.raw_text.encode()).hexdigest()})
        if cancelled:
            stats.update(stop_reason="cancelled", xml_valid=False)
        # 先保留原文和证据。没有通过 XML 验证的运行不发布成品。
        publish(outputs[1], result.raw_text)
        publish(outputs[2], json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
        if result.svg is not None and stats["xml_valid"] and not cancelled:
            publish(outputs[0], result.svg)
            print(json.dumps(stats, ensure_ascii=False))
            return 0
        print(f"未发布 SVG，停止原因 {stats['stop_reason']}", file=sys.stderr)
        return 130 if cancelled or stats["stop_reason"] == "cancelled" else 1
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)


if __name__ == "__main__":
    raise SystemExit(main())
