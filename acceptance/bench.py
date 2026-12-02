"""[INPUT] 百度 BF16 本地快照与固定测试图片。
[OUTPUT] 每次出图的原始文本、有效 SVG 和冷/热推理指标。
[POS] 在独立进程中测量 M5 单张图片并保留证据。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import argparse
from dataclasses import asdict
import errno
import hashlib
import json
from pathlib import Path
import socket
import time

from mlx_unlimited_svg.model import generate_svg, load_model

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=4)
    args = parser.parse_args()
    # 系统网络隔离在外部启用。验证未关网络时直接报告失败。
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", 9)) != errno.EPERM:
            raise RuntimeError("请通过 sandbox-exec 禁止网络后运行基准")
    start = time.perf_counter()
    model, tokenizer, *_ = load_model(str(ROOT.parent / "model"), quant="bf16")
    load_seconds = time.perf_counter() - start
    for image_index, image in enumerate(args.image):
        for index in range(args.runs):
            warm_number = index if image_index == 0 else index + 1
            label = f"warm-{warm_number}" if warm_number else "cold"
            path = args.output / image.stem / label
            path.mkdir(parents=True, exist_ok=False)
            start = time.perf_counter()
            result = generate_svg(model, tokenizer, image)
            duration = time.perf_counter() - start
            (path / "generation.txt").write_text(result.raw_text, encoding="utf-8")
            if result.svg and result.xml_valid:
                (path / "output.svg").write_text(result.svg, encoding="utf-8")
            row = dict(asdict(result.stats), valid_xml=result.xml_valid,
                       image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                       wall_generate_sec=duration, process_load_sec=load_seconds,
                       network="macOS sandbox deny network", name=image.name, run=index)
            (path / "stats.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
            print(image.name, index, result.xml_valid, row["generated_tokens"], round(duration, 2), flush=True)


if __name__ == "__main__":
    main()
