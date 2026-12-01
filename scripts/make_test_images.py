"""Create diverse test raster images (geometric logo RGBA, flowchart diagram, vector badge) for Image-to-SVG."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def make_geometric_logo(out_path: Path) -> Path:
    """Clean geometric emblem on transparent background (tests RGBA white alpha compositing)."""
    img = Image.new("RGBA", (800, 800), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)

    # Outer navy hexagon
    cx, cy, r = 400, 360, 260
    hex_pts = [
        (cx + r * math.cos(math.radians(60 * i - 30)), cy + r * math.sin(math.radians(60 * i - 30)))
        for i in range(6)
    ]
    draw.polygon(hex_pts, fill=(24, 48, 88, 255))

    # Inner coral circle & crisp white lightning/prism triangle
    draw.ellipse((235, 195, 565, 525), fill=(235, 92, 64, 255))
    draw.polygon([(400, 240), (505, 445), (295, 445)], fill=(255, 255, 255, 255))
    draw.ellipse((362, 345, 438, 421), fill=(24, 48, 88, 255))

    # Bold wordmark bar below
    draw.rounded_rectangle((210, 645, 590, 715), radius=18, fill=(24, 48, 88, 255))
    font = ImageFont.load_default(size=38)
    draw.text((285, 658), "PRISM LAB", fill=(255, 255, 255, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def make_architecture_diagram(out_path: Path) -> Path:
    """Non-square 1200x750 structured system diagram (tests aspect-preserving pad + boxes/arrows/text)."""
    img = Image.new("RGB", (1200, 750), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    font_title = ImageFont.load_default(size=32)
    font_box = ImageFont.load_default(size=24)

    draw.text((400, 38), "MLX Inference Pipeline", fill=(15, 23, 42), font=font_title)

    boxes = [
        ((70, 220, 320, 440), (219, 234, 254), (37, 99, 235), "Input Image\n2048 x 2048"),
        ((430, 220, 730, 440), (220, 252, 231), (22, 163, 74), "DeepEncoder\n1024 Tokens"),
        ((840, 220, 1130, 440), (254, 243, 199), (217, 119, 6), "MoE Decoder\n64 Experts"),
    ]
    for rect, fill, outline, label in boxes:
        draw.rounded_rectangle(rect, radius=20, fill=fill, outline=outline, width=5)
        lines = label.split("\n")
        cx = (rect[0] + rect[2]) // 2
        draw.text((cx - 85, 285), lines[0], fill=(15, 23, 42), font=font_box)
        draw.text((cx - 80, 335), lines[1], fill=(51, 65, 85), font=font_box)

    # Arrows
    for x1, x2 in [(325, 420), (735, 830)]:
        y = 330
        draw.line((x1, y, x2 - 14, y), fill=(51, 65, 85), width=6)
        draw.polygon([(x2, y), (x2 - 20, y - 12), (x2 - 20, y + 12)], fill=(51, 65, 85))

    # Bottom status bar
    draw.rounded_rectangle((280, 540, 920, 640), radius=16, fill=(226, 232, 240), outline=(100, 116, 139), width=3)
    draw.text((405, 575), "Output: Valid Vector <svg>", fill=(15, 23, 42), font=font_box)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def make_scenic_badge(out_path: Path) -> Path:
    """Layered vector-style badge illustration (sun, mountains, river, stars) cleanly clipped inside circle."""
    base = Image.new("RGB", (900, 900), (255, 255, 255))
    scene = Image.new("RGB", (900, 900), (30, 64, 124))
    draw = ImageDraw.Draw(scene)

    # Warm sun & stars
    draw.ellipse((500, 190, 680, 370), fill=(251, 191, 36))
    for sx, sy, sr in [(240, 220, 12), (330, 175, 9), (410, 250, 10), (275, 310, 8)]:
        draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(255, 255, 255))

    # Mountains + snow caps
    draw.polygon([(120, 590), (350, 310), (580, 590)], fill=(71, 85, 105))
    draw.polygon([(340, 590), (570, 340), (790, 590)], fill=(51, 65, 85))
    draw.polygon([(350, 310), (295, 380), (350, 362), (405, 380)], fill=(241, 245, 249))
    draw.polygon([(570, 340), (520, 398), (570, 384), (620, 398)], fill=(241, 245, 249))

    # Foreground green ground & teal river band clipped inside circle
    draw.rectangle((0, 585, 900, 900), fill=(16, 185, 129))
    draw.polygon([(380, 585), (490, 585), (670, 860), (220, 860)], fill=(14, 165, 233))

    mask = Image.new("L", (900, 900), 0)
    ImageDraw.Draw(mask).ellipse((70, 70, 830, 830), fill=255)
    base.paste(scene, (0, 0), mask=mask)
    ImageDraw.Draw(base).ellipse((70, 70, 830, 830), outline=(15, 23, 42), width=12)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    base.save(out_path)
    return out_path


def make_dense_chart(out_path: Path) -> Path:
    """Dense analytical chart with gridlines, grouped bars, trend line, markers, and legend (triggers multi-thousand-token SVG)."""
    img = Image.new("RGB", (1400, 900), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font_title = ImageFont.load_default(size=32)
    font_sm = ImageFont.load_default(size=18)

    draw.text((420, 32), "Quarterly Throughput & Latency Metrics", fill=(15, 23, 42), font=font_title)

    # Chart box & gridlines
    x0, y0, x1, y1 = 130, 120, 1300, 740
    draw.rectangle((x0, y0, x1, y1), fill=(248, 250, 252), outline=(148, 163, 184), width=2)
    for i in range(6):
        y = y0 + i * (y1 - y0) // 5
        draw.line((x0, y, x1, y), fill=(226, 232, 240), width=2)
        draw.text((65, y - 10), f"{100 - i*20}%", fill=(71, 85, 105), font=font_sm)

    # 12 grouped bars (3 series each = 36 bars) + trend polyline with markers
    colors = [(37, 99, 235), (16, 185, 129), (245, 158, 11)]
    pts = []
    for m in range(12):
        gx = x0 + 35 + m * 95
        draw.text((gx + 15, y1 + 15), f"M{m+1:02d}", fill=(51, 65, 85), font=font_sm)
        for s in range(3):
            val = 0.25 + 0.65 * abs(math.sin((m + 1) * 0.55 + s * 1.1))
            bh = int(val * (y1 - y0 - 40))
            bx0 = gx + s * 22
            draw.rectangle((bx0, y1 - bh, bx0 + 18, y1), fill=colors[s])
        ty = y1 - int((0.35 + 0.55 * abs(math.cos(m * 0.45))) * (y1 - y0 - 40))
        pts.append((gx + 30, ty))

    draw.line(pts, fill=(220, 38, 38), width=4)
    for px, py in pts:
        draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=(220, 38, 38), outline=(255, 255, 255), width=2)

    # Legend
    legend_items = [("BF16 MLX", colors[0]), ("8-bit MLX", colors[1]), ("4-bit MLX", colors[2]), ("Target SLA", (220, 38, 38))]
    for idx, (label, col) in enumerate(legend_items):
        lx = 260 + idx * 240
        draw.rectangle((lx, 808, lx + 26, 834), fill=col)
        draw.text((lx + 36, 810), label, fill=(15, 23, 42), font=font_sm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def make_system_dashboard(out_path: Path) -> Path:
    """Multi-panel analytics dashboard UI (KPI cards, progress bars, mini chart, table) for >2k-token SVG."""
    img = Image.new("RGB", (1400, 1000), (241, 245, 249))
    draw = ImageDraw.Draw(img)
    font_h1 = ImageFont.load_default(size=30)
    font_h2 = ImageFont.load_default(size=22)
    font_sm = ImageFont.load_default(size=17)

    # Top header bar
    draw.rectangle((0, 0, 1400, 76), fill=(15, 23, 42))
    draw.text((36, 22), "MLX Compute Telemetry", fill=(255, 255, 255), font=font_h1)
    draw.rounded_rectangle((1170, 18, 1360, 58), radius=12, fill=(16, 185, 129))
    draw.text((1205, 28), "M3 MAX LIVE", fill=(255, 255, 255), font=font_sm)

    # 4 KPI cards
    kpis = [
        ("Prefill Speed", "3,140 tok/s", (37, 99, 235)),
        ("8-bit Decode", "212 tok/s", (16, 185, 129)),
        ("4-bit Disk", "2.7 GB", (245, 158, 11)),
        ("XML Pass Rate", "100%", (139, 92, 246)),
    ]
    for i, (title, val, col) in enumerate(kpis):
        cx0 = 40 + i * 335
        draw.rounded_rectangle((cx0, 105, cx0 + 310, 235), radius=16, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
        draw.rectangle((cx0, 105, cx0 + 10, 235), fill=col)
        draw.text((cx0 + 28, 125), title, fill=(100, 116, 139), font=font_sm)
        draw.text((cx0 + 28, 165), val, fill=(15, 23, 42), font=font_h1)

    # Left panel: layer latency bars (12 decoder layers)
    draw.rounded_rectangle((40, 265, 800, 640), radius=16, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((68, 288), "MoE Layer Routing Distribution (L0 - L11)", fill=(15, 23, 42), font=font_h2)
    for l in range(12):
        bx = 75 + l * 58
        h_val = 80 + int(170 * abs(math.sin(l * 0.7 + 0.4)))
        col = (100, 116, 139) if l == 0 else (37, 99, 235)
        draw.rectangle((bx, 580 - h_val, bx + 38, 580), fill=col)
        draw.text((bx + 6, 592), f"L{l}", fill=(71, 85, 105), font=font_sm)

    # Right panel: memory breakdown progress bars
    draw.rounded_rectangle((830, 265, 1360, 640), radius=16, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((860, 288), "Memory Footprint", fill=(15, 23, 42), font=font_h2)
    mem_rows = [("BF16 Weights", 0.88, (37, 99, 235)), ("8-bit Weights", 0.56, (16, 185, 129)), ("4-bit Mixed", 0.42, (245, 158, 11)), ("4-bit Compact", 0.34, (236, 72, 153))]
    for idx, (lbl, frac, col) in enumerate(mem_rows):
        ry = 355 + idx * 65
        draw.text((860, ry), lbl, fill=(51, 65, 85), font=font_sm)
        draw.rounded_rectangle((860, ry + 26, 1320, ry + 48), radius=8, fill=(226, 232, 240))
        draw.rounded_rectangle((860, ry + 26, 860 + int(460 * frac), ry + 48), radius=8, fill=col)

    # Bottom table panel
    draw.rounded_rectangle((40, 670, 1360, 960), radius=16, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((68, 692), "Precision Summary Matrix", fill=(15, 23, 42), font=font_h2)
    headers = ["Precision", "Vision (s)", "Prefill (tok/s)", "Decode (tok/s)", "Status"]
    for c, htxt in enumerate(headers):
        draw.text((70 + c * 260, 738), htxt, fill=(100, 116, 139), font=font_sm)
    draw.line((65, 768, 1335, 768), fill=(226, 232, 240), width=2)
    rows = [
        ("BF16", "1.61 s", "3,035", "131.5", "PASS"),
        ("8-bit", "1.57 s", "2,528", "203.3", "PASS"),
        ("4-bit-mixed", "1.59 s", "2,540", "158.7", "PASS"),
        ("4-bit", "1.58 s", "2,520", "245.0", "PASS"),
    ]
    for r, row_vals in enumerate(rows):
        ry = 786 + r * 42
        for c, cell in enumerate(row_vals):
            col = (22, 163, 74) if cell == "PASS" else (15, 23, 42)
            draw.text((70 + c * 260, ry), cell, fill=col, font=font_sm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def main() -> int:
    out_dir = Path("/Users/vanch/mlx-unlimited-svg/test_images")
    p1 = make_geometric_logo(out_dir / "01_geometric_logo.png")
    p2 = make_architecture_diagram(out_dir / "02_architecture_diagram.png")
    p3 = make_scenic_badge(out_dir / "03_scenic_badge.png")
    p4 = make_dense_chart(out_dir / "04_dense_chart.png")
    p5 = make_system_dashboard(out_dir / "05_system_dashboard.png")
    print("Generated:", p1, p2, p3, p4, p5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
