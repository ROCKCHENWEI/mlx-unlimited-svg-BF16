"""[INPUT] 固定底稿与离线 BF16 运行输出。
[OUTPUT] 逐图 SVG、渲染图、结构数据和并排对照图。
[POS] 在人工验收前提取可重复核对的证据。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw, ImageFont, ImageOps

SUITE = Path(__file__).resolve().parent


def tag(element):
    return element.tag.rsplit("}", 1)[-1]


def inspect(svg):
    root = ET.fromstring(svg)
    assert tag(root) == "svg"
    nodes = list(root.iter())
    ids = {n.get("id") for n in nodes if n.get("id")}
    references = set()
    paints = set()
    opacity = Counter()
    for node in nodes:
        for key, value in node.attrib.items():
            references.update(re.findall(r"url\(\s*#([^\s)]+)\s*\)", value))
            if key.rsplit("}", 1)[-1] == "href" and value.startswith("#"):
                references.add(value[1:])
            if key in ("fill", "stroke", "stop-color") and re.fullmatch(r"#[0-9a-f]{3,8}", value, re.I):
                paints.add(value.lower())
            if key in ("opacity", "fill-opacity", "stroke-opacity", "stop-opacity"):
                opacity[key] += 1
    return {
        "view_box": root.get("viewBox"),
        "elements": dict(sorted(Counter(tag(n) for n in nodes).items())),
        "named_groups": [n.get("id") for n in nodes if tag(n) == "g" and n.get("id")],
        "text": ["".join(n.itertext()).strip() for n in nodes if tag(n) == "text"],
        "literal_paints": sorted(paints),
        "explicit_opacity_attributes": dict(opacity),
        "unresolved_local_refs": sorted(references - ids),
    }


def tile(path, size=(220, 185)):
    # 棋盘格标出实际 alpha。保持图片完整画板，不裁剪模型补边。
    canvas = Image.new("RGB", size, "#e4e7eb")
    draw = ImageDraw.Draw(canvas)
    for y in range(0, size[1], 12):
        for x in range(0, size[0], 12):
            if ((x+y)//12)%2:
                draw.rectangle((x, y, x+11, y+11), fill="#c9d0d7")
    with Image.open(path) as image:
        rgba = ImageOps.contain(image.convert("RGBA"), size, Image.Resampling.LANCZOS)
    canvas.paste(rgba, ((size[0]-rgba.width)//2, (size[1]-rgba.height)//2), rgba)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    overview = Image.new("RGB", (1012, 1165), "#f4f6f8")
    draw = ImageDraw.Draw(overview)
    title_font = ImageFont.load_default(size=26)
    regular = ImageFont.load_default(size=17)
    draw.text((24, 16), "Unlimited SVG  /  10 MG motion-design challenges", font=title_font, fill="#142c44")
    draw.text((25, 50), "Each pair: source raster (left) and rendered model output (right)", font=regular, fill="#435972")
    results = []
    for index, fixture in enumerate(sorted((SUITE / "inputs").glob("*.png"))):
        (run,) = (args.run / fixture.stem).glob("*/stats.json")
        stats = json.loads(run.read_text())
        assert stats["image_sha256"] == hashlib.sha256(fixture.read_bytes()).hexdigest()
        case = out / fixture.stem
        case.mkdir()
        payload = {"case": fixture.stem, "stats": stats}
        x, y = (24 if index%2==0 else 520), 81+215*(index//2)
        draw.text((x, y), fixture.stem.replace("-", " ", 1), font=regular, fill="#142c44")
        overview.paste(tile(fixture), (x, y+22))
        artifact = run.with_name("output.svg")
        raw = run.with_name("generation.txt").read_bytes()
        if artifact.is_file():
            data = artifact.read_bytes()
            svg = case / "output.svg"
            svg.write_bytes(data)
            payload["svg_sha256"] = hashlib.sha256(data).hexdigest()
            payload["structure"] = inspect(data)
            render = case / "render.png"
            subprocess.run(
                ["/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)(deny network*)",
                 "/usr/bin/sips", "-s", "format", "png", str(svg), "--out", str(render)],
                check=True, stdout=subprocess.DEVNULL,
            )
            overview.paste(tile(render), (x+226, y+22))
            with Image.open(render) as image:
                payload["render_alpha_extrema"] = list(image.convert("RGBA").getchannel("A").getextrema())
        else:
            data = None
            draw.text((x+230, y+60), "No valid SVG", font=regular, fill="#ad3450")
        if raw != data:
            (case / "generation.txt").write_bytes(raw)
        (case / "result.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False)+"\n")
        results.append(payload)
    overview.save(out / "comparison.jpg", quality=90, optimize=True)
    print(f"{sum('structure' in entry for entry in results)}/{len(results)} valid rendered SVGs")


if __name__ == "__main__":
    main()
