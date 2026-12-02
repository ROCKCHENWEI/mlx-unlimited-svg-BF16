"""[INPUT] 透明画片、合成图和带交叉点的短线稿。
[OUTPUT] 约束画片 alpha、中心线、预览及失败提交行为。
[POS] 用 CPU 验证工作台调用的 MG 修复模块。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""

import json
import sys
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw
import pytest

from mlx_unlimited_svg import mg_repair


CARDS = {
    "mode": "glass",
    "cards": [
        {"box": [8, 8, 64, 58], "sample": [20, 25], "radius": 2},
        {"box": [41, 26, 95, 79], "sample": [75, 42], "radius": 3},
    ],
}
NS = {"s": "http://www.w3.org/2000/svg"}


def test_independent_alpha_survives_recomposition(tmp_path):
    layers = [
        mg_repair.card_plate(
            (104, 88), mg_repair.Card(tuple(row["box"]), color, row["radius"], "")
        )
        for row, color in zip(
            CARDS["cards"], [(80, 180, 255, 110), (215, 80, 220, 140)], strict=True
        )
    ]
    original = Image.alpha_composite(*layers)
    mg_repair.build(original, CARDS, tmp_path)
    repaired = [Image.open(tmp_path / f"plate-{i:02}.png") for i in (1, 2)]
    assert [im.getchannel("A").getextrema() for im in repaired] == [(0, 110), (0, 140)]
    assert Image.alpha_composite(*repaired).tobytes() == original.tobytes()
    assert (
        Image.alpha_composite(
            repaired[0],
            mg_repair.card_plate(
                original.size,
                mg_repair.fit_cards(original, CARDS["cards"])[1],
                28,
            ),
        ).getpixel((52, 36))[3]
        == 110
    )
    layers = ET.parse(tmp_path / "repair.svg").findall("./s:g/s:rect", NS)
    assert [round(float(node.get("fill-opacity")) * 255) for node in layers] == [
        110,
        140,
    ]


def test_flattened_glass_needs_explicit_estimate(tmp_path):
    original = Image.new("RGBA", (104, 88), "#778899")
    with pytest.raises(ValueError, match="无法从该点读出 alpha"):
        mg_repair.build(original, CARDS, tmp_path)
    assert list(tmp_path.iterdir()) == []
    estimates = {
        "mode": "glass",
        "cards": [dict(row, opacity=0.4) for row in CARDS["cards"]],
    }
    mg_repair.build(original, estimates, tmp_path)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["warning"]
    assert [row["opacity_source"] for row in report["cards"]] == ["estimated"] * 2


def test_write_on_uses_centerlines_and_progressive_frames(tmp_path):
    source = Image.new("RGBA", (120, 100), "#eff3f8")
    draw = ImageDraw.Draw(source)
    draw.line([(15, 48), (105, 48)], width=5, fill="#172e49")
    draw.line([(60, 16), (60, 48)], width=5, fill="#172e49")
    mg_repair.build(source, {"mode": "stroke", "threshold": 64}, tmp_path)
    paths = ET.parse(tmp_path / "repair.svg").findall("./s:g/s:path", NS)
    assert len(paths) == 3
    assert all(
        node.get("fill") == "none" and "Z" not in node.get("d") for node in paths
    )
    with Image.open(tmp_path / "preview.webp") as preview:
        counts = []
        for index in [0, 5, 17, preview.n_frames - 1]:
            preview.seek(index)
            counts.append(
                sum(r < 128 for r, _, _ in preview.convert("RGB").get_flattened_data())
            )
        assert counts[0] == 0
        assert counts == sorted(set(counts))


def test_cli_failure_keeps_handoff_untouched(tmp_path, monkeypatch):
    image = tmp_path / "in.png"
    Image.new("RGB", (104, 88), "#778899").save(image)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(CARDS))
    out = tmp_path / "job"
    monkeypatch.setattr(
        sys,
        "argv",
        ["mg_repair", "--input", str(image), "--spec", str(spec), "--output", str(out)],
    )
    assert mg_repair.main() == 2
    assert not out.exists()
    assert set(tmp_path.iterdir()) == {image, spec}


def test_uniform_semitransparent_backdrop_is_not_a_measured_card(tmp_path):
    original = Image.new("RGBA", (104, 88), (85, 150, 200, 110))
    with pytest.raises(ValueError, match="无法从该点读出 alpha"):
        mg_repair.build(original, CARDS, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_transparent_white_line_and_small_dot_remain_visible(tmp_path):
    source = Image.new("RGBA", (120, 100))
    draw = ImageDraw.Draw(source)
    draw.line([(15, 48), (105, 48)], width=5, fill="white")
    draw.ellipse((15, 15, 24, 24), fill="white")
    draw.point((50, 15), "white")
    mg_repair.build(source, {"mode": "stroke"}, tmp_path)
    paths = ET.parse(tmp_path / "repair.svg").findall("./s:g/s:path", NS)
    assert len(paths) == 2
    with Image.open(tmp_path / "preview.webp") as preview:
        start = preview.convert("RGB")
        preview.seek(preview.n_frames - 1)
        end = preview.convert("RGB")
    assert start.getpixel((20, 20)) != end.getpixel((20, 20))
    assert start.getpixel((60, 48)) != end.getpixel((60, 48))
