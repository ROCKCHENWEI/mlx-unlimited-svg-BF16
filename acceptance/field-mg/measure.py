"""[INPUT] 现场像素样本、人工卡片标注及离线 BF16 输出。
[OUTPUT] 实际动效、逐帧指标和可追溯的前后对照。
[POS] 与修复模块共用入口，并独立渲染原始 SVG 及修复 SVG。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from mlx_unlimited_svg.checkpoint import DIGESTS, REVISION, WEIGHT_FILE
from mlx_unlimited_svg.mg_repair import build, load_raster

ROOT = Path(__file__).resolve().parent
NS = "{http://www.w3.org/2000/svg}"
STEEL = "#172e49"
LABEL = ImageFont.load_default(size=15)
SMALL = ImageFont.load_default(size=12)
ET.register_namespace("", NS.strip("{}"))


def render(svg, temp):
    png = temp / "render.png"
    subprocess.run(
        ["sips", "-s", "format", "png", str(svg), "--out", str(png)],
        check=True,
        capture_output=True,
    )
    with Image.open(png) as im:
        return im.convert("RGBA")


def source_view(square, size):
    w, h = square.size
    content = min(w, h) * min(size) / max(size)
    pad = round((min(w, h) - content) / 2)
    box = (0, pad, w, h - pad) if size[0] >= size[1] else (pad, 0, w - pad, h)
    return square.crop(box).resize(size, Image.Resampling.LANCZOS)


def flatten(image, bg):
    canvas = Image.new("RGBA", image.size, bg)
    canvas.alpha_composite(image)
    return canvas.convert("RGB")


def ink_mask(im, bg):
    rgb = np.asarray(flatten(im, bg), dtype=np.int16)
    return np.max(np.abs(rgb - np.asarray(bg)), axis=2) >= 64


def match_ink(original, candidate):
    def near(mask):
        return (
            np.array(
                Image.fromarray(mask.astype(np.uint8) * 255).filter(
                    ImageFilter.MaxFilter(5)
                )
            )
            > 0
        )

    return {
        "recall_2px": round(
            float((original & near(candidate)).sum() / original.sum()), 4
        ),
        "precision_2px": round(
            float((candidate & near(original)).sum() / candidate.sum()), 4
        )
        if candidate.any()
        else 0.0,
    }


def compare_frame(left, right, name, left_note, right_note, progress):
    width = 420
    dest = Image.new("RGB", (880, 338), "#101c2a")
    drawing = ImageDraw.Draw(dest)
    drawing.text((19, 12), name, font=LABEL, fill="#f1f7ff")
    for index, (im, label) in enumerate([(left, left_note), (right, right_note)]):
        x = 19 + index * 432
        drawing.rounded_rectangle((x - 1, 40, x + width, 297), radius=7, fill="#1c3046")
        im = im.copy()
        im.thumbnail((width - 8, 250), Image.Resampling.LANCZOS)
        dest.paste(im, (x + (width - im.width) // 2, 40 + (258 - im.height) // 2))
        drawing.text((x + 4, 302), label, font=SMALL, fill="#9bbcd9")
    drawing.rectangle((19, 327, 861, 329), fill="#385472")
    drawing.rectangle((19, 327, 19 + round(842 * progress), 329), fill="#61e5da")
    return dest


def glass_baseline(model, source_size, temp, frame, n_frames):
    # 对原模型的两组底色做同一位移动画。固定画出的交叠片留在原位。
    tree = ET.parse(model)
    shift = 0.09 * 1024 * (1 - np.cos(2 * np.pi * frame / (n_frames - 1))) / 2
    groups = {node.get("id"): node for node in tree.getroot().findall(f"{NS}g")}
    assert {"rear-panel", "front-panel"} <= groups.keys()
    for name in ("rear-panel", "front-panel"):
        group = groups[name]
        delta = -shift if group.get("id") == "rear-panel" else shift
        group.set("transform", f"translate({delta:.3f} 0)")
    moved = temp / "baseline-motion.svg"
    tree.write(moved, encoding="utf-8")
    return source_view(render(moved, temp), source_size)


def compare(case, source, out, spec, temp):
    model = out / "model.svg"
    before = source_view(render(model, temp), source.size)
    after = render(out / "repair.svg", temp)
    report = json.loads((out / "report.json").read_text())
    repaired_frames = []
    with Image.open(out / "preview.webp") as preview:
        for index in range(preview.n_frames):
            preview.seek(index)
            repaired = preview.convert("RGB")
            repeats, rem = divmod(preview.info["duration"], 80)
            assert repeats and rem == 0
            repaired_frames.extend([repaired] * repeats)
    n_frames = len(repaired_frames)
    evidence = {
        "frames": n_frames,
        "frame_ms": 80,
        "mode": spec["mode"],
        "model_svg_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    }
    if spec["mode"] == "stroke":
        bg = tuple(report["background"])
        source_ink = ink_mask(source, bg)
        evidence.update(
            paths=report["paths"],
            before=match_ink(source_ink, ink_mask(before, bg)),
            after=match_ink(source_ink, ink_mask(after, bg)),
        )
        counts = [
            int(ink_mask(frame.convert("RGBA"), bg).sum()) for frame in repaired_frames
        ]
        evidence["write_on_ink_pixels"] = counts
        assert (
            counts[0] == 0
            and counts[len(counts) // 2] > 0
            and counts[-1] > counts[len(counts) // 2]
        )
        assert counts == sorted(counts)
        assert (
            evidence["after"]["recall_2px"] >= 0.97
            and evidence["after"]["precision_2px"] >= 0.97
        )
        baseline = flatten(before, bg)
        left_note, right_note = (
            "BF16 filled contours / wipe",
            "Auto centerlines / write-on",
        )
    elif case == "glass-alpha-handoff":
        plates = [Image.open(out / f"plate-{i:02}.png").convert("RGBA") for i in (1, 2)]
        sample_points = [tuple(row["sample"]) for row in spec["cards"]]
        a, b = (row["box"] for row in spec["cards"])
        overlap = (
            (max(a[0], b[0]) + min(a[2], b[2])) // 2,
            (max(a[1], b[1]) + min(a[3], b[3])) // 2,
        )
        points = sample_points + [overlap]
        recomposed = Image.alpha_composite(*plates)
        a0 = source.getchannel("A")
        a1 = recomposed.getchannel("A")
        expected = [a0.getpixel(p) for p in points]
        result = [a1.getpixel(p) for p in points]
        rendered_alpha = [after.getpixel(p)[3] for p in points]
        assert rendered_alpha == result == expected and all(
            0 < alpha < 255 for alpha in result
        )
        separation = Image.new("RGBA", source.size)
        separation.alpha_composite(plates[0], (-round(source.width * 0.09), 0))
        separation.alpha_composite(plates[1], (round(source.width * 0.09), 0))
        midpoint_point = (overlap[0] - round(source.width * 0.07), overlap[1])
        evidence.update(
            points=points,
            source_alpha=expected,
            repaired_alpha=result,
            svg_alpha=rendered_alpha,
            bf16_alpha=[before.getpixel(p)[3] for p in points],
            separation_point=midpoint_point,
            alpha_before_separation=recomposed.getpixel(midpoint_point)[3],
            alpha_after_separation=separation.getpixel(midpoint_point)[3],
        )
        assert evidence["alpha_before_separation"] != evidence["alpha_after_separation"]
        left_note, right_note = (
            "BF16 groups move / overlap baked",
            "Independent RGBA / live overlap",
        )
    else:
        left_note, right_note = (
            "BF16 from opaque frame",
            "Manual alpha estimate / flat fills only",
        )
        evidence["alpha_recovery_rejected"] = True
    frames = []
    for index, repaired in enumerate(repaired_frames):
        pct = index / (n_frames - 1)
        if spec["mode"] == "stroke":
            left = Image.new("RGB", baseline.size, bg)
            edge = round(baseline.width * min(1, index / (n_frames - 7)))
            if edge:
                left.paste(baseline.crop((0, 0, edge, baseline.height)))
        elif case == "glass-alpha-handoff":
            left = flatten(
                glass_baseline(model, source.size, temp, index, n_frames), STEEL
            )
        else:
            left = flatten(before, STEEL)
        frames.append(
            compare_frame(left, repaired, case.upper(), left_note, right_note, pct)
        )
    frames[0].save(
        out / "comparison.webp",
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
        quality=83,
        method=4,
    )
    frames[n_frames // 2 if spec["mode"] == "glass" else -1].save(
        out / "comparison.jpg", quality=90
    )
    evidence["changing_frames"] = sum(
        ImageChops.difference(a, b).getbbox() is not None
        for a, b in zip(repaired_frames, repaired_frames[1:])
    )
    assert evidence["changing_frames"] > 10
    (out / "checks.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n"
    )
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path, help="acceptance/bench.py 的运行目录")
    parser.add_argument("output", type=Path, help="尚未使用的输出目录")
    args = parser.parse_args()
    args.output.mkdir()
    cases = json.loads((ROOT / "annotations.json").read_text())
    with tempfile.TemporaryDirectory() as path:
        for case, spec in cases.items():
            image = load_raster(ROOT / "inputs" / f"{case}.png")
            out = args.output / case
            out.mkdir()
            if case == "opus-glass":
                no_estimate = {
                    "mode": "glass",
                    "cards": [
                        {k: v for k, v in row.items() if k != "opacity"}
                        for row in spec["cards"]
                    ],
                }
                try:
                    build(image, no_estimate, out)
                except ValueError as error:
                    if "无法从该点读出 alpha" not in str(error):
                        raise
                    (out / "auto-rejected.txt").write_text(str(error) + "\n")
                else:
                    raise AssertionError("Opaque source incorrectly accepted")
            build(image, spec, out)
            (raw,) = (args.baseline / case).glob("*/output.svg")
            model_stats = json.loads((raw.parent / "stats.json").read_text())
            input_hash = hashlib.sha256(
                (ROOT / "inputs" / f"{case}.png").read_bytes()
            ).hexdigest()
            assert model_stats["image_sha256"] == input_hash
            assert model_stats["quantization"] == "bf16" and model_stats["valid_xml"]
            assert model_stats["stop_reason"] == "eos"
            assert model_stats["weight_sha256"] == DIGESTS[WEIGHT_FILE]
            assert model_stats["model_revision"] == REVISION
            shutil.copyfile(raw, out / "model.svg")
            shutil.copyfile(raw.parent / "stats.json", out / "model-stats.json")
            print(case, compare(case, image, out, spec, Path(path)), flush=True)


if __name__ == "__main__":
    main()
