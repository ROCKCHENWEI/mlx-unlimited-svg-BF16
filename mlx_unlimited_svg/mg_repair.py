"""[INPUT] 原始栅格、卡片取样标注或线稿阈值。
[OUTPUT] 透明独立画片、SVG 中心线、动效预览与检查报告。
[POS] 在模型之外重建 MG 资产，可由工作台独立调用。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import tempfile
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageOps

MAX_SIDE = 4096
FIT_SIDE = 768
STEPS = 36


@dataclass(frozen=True)
class Card:
    box: tuple[int, int, int, int]
    color: tuple[int, int, int, int]
    radius: float
    source: str


def load_raster(path: Path) -> Image.Image:
    with Image.open(path) as opened:
        if max(opened.size) > MAX_SIDE or min(opened.size) < 8:
            raise ValueError("图片边长须在 8 到 4096 像素之间")
        return ImageOps.exif_transpose(opened).convert("RGBA")


def location(value, size):
    if (
        not isinstance(value, list)
        or len(value) != len(size)
        or any(
            type(v) is not int or not 0 <= v < limit
            for v, limit in zip(value, size, strict=True)
        )
    ):
        raise ValueError("矩形或取样点超出画板")
    return tuple(value)


def fit_cards(image: Image.Image, specs: list[dict]) -> list[Card]:
    if (
        not isinstance(specs, list)
        or not 1 <= len(specs) <= 8
        or any(not isinstance(s, dict) for s in specs)
    ):
        raise ValueError("请按从后到前提供 1 至 8 张卡片")
    w, h = image.size
    boxes = [location(s.get("box"), (w, h, w + 1, h + 1)) for s in specs]
    if any(x1 - x0 < 8 or y1 - y0 < 8 for x0, y0, x1, y1 in boxes):
        raise ValueError("卡片矩形过小或方向不正确")

    clear_outside = np.array(image.getchannel("A")) == 0
    for x0, y0, x1, y1 in boxes:
        clear_outside[y0:y1, x0:x1] = False
    has_clear_background = bool(clear_outside.any())

    result = []
    for index, (spec, box) in enumerate(zip(specs, boxes, strict=True)):
        x0, y0, x1, y1 = box
        x, y = location(spec.get("sample"), image.size)
        if not (x0 + 2 <= x < x1 - 2 and y0 + 2 <= y < y1 - 2):
            raise ValueError(f"第 {index + 1} 张卡片需要内部取样点")
        if any(
            a - 2 <= x < c + 2 and b - 2 <= y < d + 2
            for i, (a, b, c, d) in enumerate(boxes)
            if i != index
        ):
            raise ValueError(f"第 {index + 1} 张卡片应在无交叠区域取样")
        radius = spec.get("radius", 16)
        if (
            type(radius) not in (int, float)
            or not math.isfinite(radius)
            or not 0 <= radius <= min(x1 - x0, y1 - y0) / 2
        ):
            raise ValueError(f"第 {index + 1} 张卡片圆角超出范围")
        pixels = np.asarray(image.crop((x - 2, y - 2, x + 3, y + 3))).reshape(-1, 4)
        rgb_alpha = np.round(np.median(pixels, axis=0)).astype(int).tolist()
        opacity = spec.get("opacity")
        if opacity is None:
            if not has_clear_background or not 0 < rgb_alpha[3] < 255:
                raise ValueError(
                    f"第 {index + 1} 张卡片无法从该点读出 alpha，请取样原始透明图或明确填写估计透明度"
                )
            if (
                int(np.ptp(pixels[:, 3])) > 12
                or int(np.max(np.ptp(pixels[:, :3], axis=0))) > 24
            ):
                raise ValueError(
                    f"第 {index + 1} 张卡片取样落在纹理或边缘，请移到干净的填色处"
                )
            source = "measured_rgba"
        else:
            if (
                type(opacity) not in (int, float)
                or not math.isfinite(opacity)
                or not 0 < opacity < 1
            ):
                raise ValueError("估计透明度须在 0 和 1 之间")
            rgb_alpha[3] = round(opacity * 255)
            if not 0 < rgb_alpha[3] < 255:
                raise ValueError("估计透明度四舍五入后必须为 1 到 254 的 alpha 值")
            source = "estimated"
        result.append(Card(box, tuple(rgb_alpha), radius, source))
    return result


def svg_root(w, h):
    return ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": str(w),
            "height": str(h),
            "viewBox": f"0 0 {w} {h}",
        },
    )


def glass_svg(size, cards):
    root = svg_root(*size)
    for i, card in enumerate(cards, 1):
        group = ET.SubElement(root, "g", id=f"card-{i:02}")
        x0, y0, x1, y1 = card.box
        r, g, b, a = card.color
        ET.SubElement(
            group,
            "rect",
            x=str(x0),
            y=str(y0),
            width=str(x1 - x0),
            height=str(y1 - y0),
            rx=str(card.radius),
            fill=f"#{r:02x}{g:02x}{b:02x}",
            attrib={"fill-opacity": f"{a / 255:.8f}"},
        )
    return root


def card_plate(size, card, shift=0):
    dest = Image.new("RGBA", size)
    x0, y0, x1, y1 = card.box
    ImageDraw.Draw(dest).rounded_rectangle(
        (x0 + shift, y0, x1 - 1 + shift, y1 - 1), card.radius, fill=card.color
    )
    return dest


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang–Suen thinning preserves one-pixel-wide connectivity."""
    raster = np.pad(mask.astype(bool), 1)
    for _ in range(96):
        changed = False
        for first in (True, False):
            a = raster[1:-1, 1:-1]
            n, ne, e, se, s, sw, w, nw = (
                raster[:-2, 1:-1],
                raster[:-2, 2:],
                raster[1:-1, 2:],
                raster[2:, 2:],
                raster[2:, 1:-1],
                raster[2:, :-2],
                raster[1:-1, :-2],
                raster[:-2, :-2],
            )
            neighbors = (n, ne, e, se, s, sw, w, nw)
            count = sum(neighbor.astype(np.uint8) for neighbor in neighbors)
            transitions = sum(
                (~p & q).astype(np.uint8)
                for p, q in zip(neighbors, neighbors[1:] + neighbors[:1], strict=True)
            )
            preserve = (
                ((n & e & s) | (e & s & w)) if first else ((n & e & w) | (n & s & w))
            )
            remove = a & (count >= 2) & (count <= 6) & (transitions == 1) & ~preserve
            # 偶数直径的圆点会缩成孤立的 2×2。保留一个中心像素。
            vanishes = remove & (count == 3)
            isolated = (
                vanishes[:-1, :-1]
                & vanishes[1:, :-1]
                & vanishes[:-1, 1:]
                & vanishes[1:, 1:]
            )
            remove[:-1, :-1] &= ~isolated
            if remove.any():
                a[remove] = False
                changed = True
        if not changed:
            return raster[1:-1, 1:-1]
    raise ValueError("图形过粗，无法可靠提取中心线")


def skeleton_paths(mask):
    points = {tuple(point) for point in np.argwhere(mask).tolist()}
    if len(points) > 55_000:
        raise ValueError("线稿过密，请裁切后分段处理")
    graph = defaultdict(list)
    for y, x in points:
        for dy, dx in (
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ):
            other = y + dy, x + dx
            if other not in points:
                continue
            if dx and dy and ((y + dy, x) in points or (y, x + dx) in points):
                continue
            graph[y, x].append(other)
    visited = set()
    paths = []
    junctions = [p for p in points if len(graph.get(p, ())) != 2]
    for start in sorted(junctions) + sorted(points - set(junctions)):
        if start not in graph:
            paths.append([start, start])
        for next_point in graph.get(start, ()):
            edge = tuple(sorted((start, next_point)))
            if edge in visited:
                continue
            chain = [start, next_point]
            visited.add(edge)
            while len(graph[chain[-1]]) == 2:
                nxt = next(
                    neighbor for neighbor in graph[chain[-1]] if neighbor != chain[-2]
                )
                edge = tuple(sorted((chain[-1], nxt)))
                if edge in visited:
                    break
                visited.add(edge)
                chain.append(nxt)
            if len(chain) >= 4 or len(graph[start]) == len(graph[chain[-1]]) == 1:
                paths.append(chain)
    if not paths or len(paths) > 400:
        raise ValueError("无法稳定分离笔画，请使用清晰、低噪声的线稿")
    return paths


def simplify(points, tolerance=0.7):
    keep = {0, len(points) - 1}
    work = [(0, len(points) - 1)]
    while work:
        a, b = work.pop()
        if b - a < 2:
            continue
        step = points[b] - points[a]
        rel = points[a + 1 : b] - points[a]
        norm = float(step @ step)
        delta = (
            rel if not norm else rel - np.clip(rel @ step / norm, 0, 1)[:, None] * step
        )
        errors = (delta**2).sum(axis=1)
        turn = int(np.argmax(errors))
        if errors[turn] > tolerance**2:
            pivot = a + 1 + turn
            keep.add(pivot)
            work.extend(((a, pivot), (pivot, b)))
    return points[sorted(keep)]


def fit_strokes(image, threshold):
    if type(threshold) is not int or not 1 <= threshold <= 255:
        raise ValueError("线稿阈值须为 1 到 255 的整数")
    resized = image.copy()
    resized.thumbnail((FIT_SIDE, FIT_SIDE), Image.Resampling.LANCZOS)
    pixels = np.asarray(resized)
    alpha = pixels[:, :, 3]
    alpha_used = bool((alpha < 16).mean() > 0.18 and (alpha >= 128).any())
    if alpha_used:
        mask = alpha >= threshold
        ink = pixels[mask, :3]
        bg = (
            (255, 255, 255)
            if not ink.size or np.median(ink.mean(axis=1)) < 135
            else (23, 46, 73)
        )
    else:
        rgb = pixels[:, :, :3].astype(np.int16)
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        bg = tuple(int(v) for v in np.median(border, axis=0))
        mask = np.max(np.abs(rgb - np.array(bg)), axis=2) >= threshold
    ratio = float(mask.mean())
    if not 0.00015 <= ratio <= 0.28:
        raise ValueError("没有找到可用线稿，建议裁切并调整阈值，避开实心图形与花纹背景")
    paths = skeleton_paths(thin(mask))
    sx, sy = image.width / resized.width, image.height / resized.height
    strokes = []
    # 以局部中心到背景的距离估计描边宽度。
    padded = np.pad(mask, 12)
    yy, xx = np.mgrid[-12:13, -12:13]
    radii = np.sqrt(xx**2 + yy**2)
    for chain in paths:
        samples = chain[:: max(1, len(chain) // 18)]
        measures = []
        for y, x in samples:
            region = padded[y : y + 25, x : x + 25]
            measures.append(float(radii[~region].min()) if not region.all() else 13.0)
        radius = float(np.median(measures))
        # 短小孤立骨架可能是句点，也可能是单像素噪声。
        if len(chain) < 4 and radius < 2.5:
            continue
        if radius > 11:
            raise ValueError("检测到较厚的实心区域，中心线不适合直接用于逐笔")
        color = tuple(
            int(v) for v in np.median([pixels[y, x, :3] for y, x in samples], axis=0)
        )
        points = simplify(np.array([(x + 0.5, y + 0.5) for y, x in chain]))
        if len(chain) == 2 and chain[0] == chain[1]:
            points[1, 0] += 0.01
        strokes.append(
            (
                points * np.array([sx, sy]),
                color,
                max(1.0, (radius * 2 - 0.7) * (sx + sy) / 2),
            )
        )
    if not strokes:
        raise ValueError("没有找到可用笔画，请调整阈值或减少噪声")
    strokes.sort(key=lambda row: (float(row[0][0, 1]), float(row[0][0, 0])))
    return strokes, bg, ratio, alpha_used


def trace_svg(size, strokes):
    root = svg_root(*size)
    for index, (points, color, width) in enumerate(strokes, 1):
        group = ET.SubElement(root, "g", id=f"stroke-{index:03}")
        d = "M" + " L".join(f"{x:.3f} {y:.3f}" for x, y in points)
        ET.SubElement(
            group,
            "path",
            d=d,
            stroke="#%02x%02x%02x" % color,
            fill="none",
            attrib={
                "stroke-width": f"{width:.3f}",
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
            },
        )
    return root


def shorten(points, portion):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    totals = np.cumsum(lengths)
    if portion >= 1:
        return points
    at = portion * totals[-1]
    end = int(np.searchsorted(totals, at))
    start = totals[end - 1] if end else 0
    fraction = (at - start) / lengths[end] if lengths[end] else 0
    return np.concatenate(
        (
            points[: end + 1],
            (points[end] + (points[end + 1] - points[end]) * fraction)[None, :],
        )
    )


def draw_strokes(size, strokes, progress, bg=None):
    im = Image.new("RGBA", size, (*bg, 255) if bg else (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    for i, (points, color, width) in enumerate(strokes):
        portion = max(0, min(1, progress * (len(strokes) + 1) - i))
        if portion <= 0:
            break
        shown = shorten(points, portion)
        draw.line(
            [tuple(point) for point in shown],
            fill=color,
            width=max(1, round(width)),
            joint="curve",
        )
        r = (width - 1) / 2
        for x, y in shown[[0, -1]]:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    return im


def preview_scale(size):
    scale = min(1, 640 / max(size))
    return tuple(max(1, round(d * scale)) for d in size), scale


def grid(size):
    im = Image.new("RGBA", size, "#172e49")
    draw = ImageDraw.Draw(im)
    for y in range(0, size[1], 24):
        for x in range(0, size[0], 24):
            if (x // 24 + y // 24) % 2:
                draw.rectangle((x, y, x + 23, y + 23), fill="#375671")
    return im


def build(image, spec, out):
    mode = spec.get("mode")
    size, scale = preview_scale(image.size)
    frames = []
    report = {
        "mode": mode,
        "width": image.width,
        "height": image.height,
        "source_frame": 0,
    }
    if mode == "glass":
        cards = fit_cards(image, spec.get("cards"))
        svg = glass_svg(image.size, cards)
        report["cards"] = [
            {
                "box": c.box,
                "rgb": c.color[:3],
                "opacity": c.color[3] / 255,
                "opacity_source": c.source,
                "radius": c.radius,
            }
            for c in cards
        ]
        if any(card.source == "estimated" for card in cards):
            report["warning"] = (
                "颜色取自合成像素，透明度为人工估计，重新叠加时颜色会变化。"
            )
        for index, card in enumerate(cards, 1):
            card_plate(image.size, card).save(out / f"plate-{index:02}.png")
        small = [
            Card(
                tuple(round(d * scale) for d in c.box),
                c.color,
                c.radius * scale,
                c.source,
            )
            for c in cards
        ]
        backdrop = grid(size)
        for i in range(STEPS):
            frame = backdrop.copy()
            slide = (1 - math.cos(2 * math.pi * i / (STEPS - 1))) / 2
            for j, card in enumerate(small):
                sign = 1 if j % 2 else -1
                frame.alpha_composite(
                    card_plate(size, card, round(slide * sign * size[0] * 0.09))
                )
            frames.append(frame)
    elif mode == "stroke":
        strokes, bg, ratio, alpha_used = fit_strokes(image, spec.get("threshold", 64))
        svg = trace_svg(image.size, strokes)
        report.update(
            paths=len(strokes),
            foreground_ratio=ratio,
            mask_source="alpha" if alpha_used else "border_color",
            background=bg,
            order="top_to_bottom",
            stroke_opacity="opaque",
        )
        small = [(p * scale, c, width * scale) for p, c, width in strokes]
        for i in range(STEPS):
            frames.append(draw_strokes(size, small, min(1, i / (STEPS - 7)), bg))
    else:
        raise ValueError("修复模式无效")
    ET.ElementTree(svg).write(
        out / "repair.svg", encoding="utf-8", xml_declaration=True
    )
    frames[0].save(
        out / "preview.webp",
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
        quality=88,
    )
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Repair glass cards or extract open centerline paths"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        image = load_raster(args.input)
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        if not isinstance(spec, dict) or args.output.exists():
            raise ValueError("参数必须是对象，输出目录必须尚未使用")
        with tempfile.TemporaryDirectory(
            dir=args.output.parent, prefix=".repair-"
        ) as staging:
            candidate = Path(staging) / "result"
            candidate.mkdir()
            build(image, spec, candidate)
            candidate.rename(args.output)
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
