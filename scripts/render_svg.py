"""Render SVG files to high-resolution PNG using headless Google Chrome (with ImageMagick fallback)."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree


CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _extract_viewbox_size(svg_text: str, default: int = 1024) -> tuple[int, int]:
    try:
        root = ElementTree.fromstring(svg_text)
        vb = root.attrib.get("viewBox") or root.attrib.get("viewbox")
        if vb:
            parts = [float(x) for x in re.split(r"[\s,]+", vb.strip()) if x]
            if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
                w, h = parts[2], parts[3]
                scale = default / max(w, h)
                return max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    except Exception:
        pass
    return default, default


def render_svg_to_png(svg_path: str | Path, png_path: str | Path, size: int = 1024) -> Path:
    svg_p = Path(svg_path).resolve()
    png_p = Path(png_path).resolve()
    png_p.parent.mkdir(parents=True, exist_ok=True)

    svg_text = svg_p.read_text(encoding="utf-8")
    w, h = _extract_viewbox_size(svg_text, default=size)

    if Path(CHROME_BIN).exists():
        html_path = png_p.with_suffix(".render_tmp.html")
        html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
html, body {{
  margin: 0;
  padding: 0;
  width: {w}px;
  height: {h}px;
  background: white;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
}}
svg {{
  width: {w}px;
  height: {h}px;
  display: block;
}}
</style>
</head>
<body>
{svg_text}
</body>
</html>"""
        html_path.write_text(html, encoding="utf-8")
        try:
            subprocess.run(
                [
                    CHROME_BIN,
                    "--headless=new",
                    "--disable-gpu",
                    "--hide-scrollbars",
                    f"--window-size={w},{h}",
                    f"--screenshot={png_p}",
                    html_path.as_uri(),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if png_p.exists() and png_p.stat().st_size > 0:
                return png_p
        finally:
            if html_path.exists():
                html_path.unlink()

    subprocess.run(
        ["magick", "-background", "white", str(svg_p), "-resize", f"{w}x{h}", str(png_p)],
        check=True,
    )
    return png_p


def main() -> int:
    parser = argparse.ArgumentParser(description="Render SVG to PNG")
    parser.add_argument("svg", type=str)
    parser.add_argument("png", type=str)
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    out = render_svg_to_png(args.svg, args.png, size=args.size)
    print(f"Rendered {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
