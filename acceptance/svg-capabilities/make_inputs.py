"""[INPUT] 十种 MG 镜头所需的固定几何、颜色和文案。
[OUTPUT] 无外部图像依赖的横版 PNG 底稿。
[POS] 提供可公开重跑且能核对元素的挑战样本。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "inputs"
SIZE = (1024, 576)
INK, PAPER, TEAL, BLUE, GOLD, CORAL = "#142b45", "#f7f0de", "#178690", "#527aab", "#f6c361", "#eb8068"
CJK = "/System/Library/Fonts/STHeiti Medium.ttc"

# 参考底稿和矢量修复共用同一组几何。
GLASS_CARDS = (
    ("rear-panel", (142, 143, 650, 390), (32, 133, 162, 126)),
    ("front-panel", (369, 224, 873, 463), (237, 113, 86, 153)),
    ("translucent-vertical-band", (454, 150, 620, 481), (241, 195, 87, 116)),
)
GLASS_RING = (466, 272, 558, 364)
OUTER_ARC = ((132, 69, 897, 517), 13, 333, INK, 4)
INNER_ARCS = tuple(
    ((316+i*18, 105+i*17, 728-i*18, 477-i*17), 208, 515, INK if i%2==0 else BLUE, 3)
    for i in range(7)
)
TRACE = ((172, 432), (287, 373), (444, 441), (552, 354), (735, 439), (862, 350))
TICKS = tuple((192+k*40, 525 if k%4 else 534) for k in range(17))


def canvas(bg=PAPER):
    image = Image.new("RGB", SIZE, bg)
    return image, ImageDraw.Draw(image)


def text(draw, xy, value, size=28, color=INK, cjk=False, anchor="mm"):
    font = ImageFont.truetype(CJK, size) if cjk else ImageFont.load_default(size=size)
    draw.text(xy, value, font=font, fill=color, anchor=anchor)


def save(image, name):
    image.save(OUT / f"{name}.png")


def logo():
    im, d = canvas(INK)
    for x in (386, 502, 618):
        d.ellipse((x-106, 112, x+106, 324), outline=GOLD, width=13)
    d.polygon([(500, 125), (578, 287), (422, 287)], fill=TEAL)
    d.ellipse((475, 215, 525, 265), fill=INK)
    d.rectangle((326, 367, 678, 372), fill=CORAL)
    text(d, (502, 419), "ORBIT STUDIO", 46, PAPER)
    text(d, (502, 476), "MOTION / 024", 21, GOLD)
    save(im, "01-logo-reveal")


def title():
    im, d = canvas(INK)
    d.polygon([(54, 480), (977, 464), (977, 496), (54, 516)], fill=TEAL)
    d.rounded_rectangle((72, 62, 162, 113), 14, fill=CORAL)
    text(d, (117, 89), "07", 30, PAPER)
    for i, (lead, rest) in enumerate([("城市", "灯光"), ("城巿", "灯光")]):
        y = 206+i*125
        text(d, (90, y), lead, 79, PAPER, True, "lm")
        text(d, (286, y), rest, 79, GOLD, True, "lm")
    text(d, (956, 428), "URBAN LIGHTS  /  ACT 07", 24, PAPER, anchor="rm")
    save(im, "02-kinetic-title")


def chart():
    im, d = canvas()
    text(d, (504, 53), "镜头素材  ·  本周进度", 41, cjk=True)
    rows = [("街景", 86, 68), ("人物", 57, 75), ("图标", 34, 43), ("灯光", 72, 27)]
    for i, (name, planned, actual) in enumerate(rows):
        y = 146+i*103
        text(d, (109, y+16), name, 30, cjk=True)
        for j, (value, color) in enumerate(((planned, BLUE), (actual, TEAL))):
            by = y + 36*j
            d.rectangle((187, by-11, 187+value*7, by+11), fill=color)
            text(d, (207+value*7, by), str(value), 23, anchor="lm")
    save(im, "03-animated-data")


def connectors():
    im, d = canvas()
    for x, y, name, col in [(155, 126, "INPUT", TEAL), (512, 126, "TRACE", BLUE),
                            (869, 126, "EXPORT", TEAL), (512, 441, "RETRY", CORAL)]:
        d.rounded_rectangle((x-93, y-39, x+93, y+39), 11, fill=col)
        text(d, (x, y), name, 30, PAPER)
    y = 126
    for x in (318, 675):
        d.line((x-61, y, x+61, y), fill=INK, width=4)
        d.polygon([(x+61, y), (x+45, y-8), (x+45, y+8)], fill=INK)
    d.line([(512, 174), (512, 388)], fill=CORAL, width=5)
    d.polygon([(512, 396), (503, 379), (521, 379)], fill=CORAL)
    d.line([(768, 173), (768, 288), (153, 288), (153, 177)], fill=TEAL, width=5)
    d.polygon([(153, 173), (145, 189), (161, 189)], fill=TEAL)
    text(d, (582, 380), "FAIL", 20, CORAL)
    text(d, (686, 322), "FEEDBACK", 20, TEAL)
    save(im, "04-path-flow")


def gradient():
    im, d = canvas(INK)
    for x in range(123, 901):
        t = (x-123)/777
        d.line((x, 94, x, 482), fill=(round(43+166*t), round(108+25*t), round(163-35*t)))
    for radius in range(165, 0, -1):
        t = radius/165
        rgb = tuple(round(a + (b-a)*t) for a,b in zip((255, 247, 185), (227, 93, 71)))
        d.ellipse((512-radius, 288-radius, 512+radius, 288+radius), fill=rgb)
    d.polygon([(512, 177), (607, 339), (417, 339)], fill=INK)
    d.ellipse((493, 263, 531, 301), fill=PAPER)
    save(im, "05-gradient-sweep")


def alpha():
    im = Image.new("RGBA", SIZE)
    for _, box, paint in GLASS_CARDS:
        layer = Image.new("RGBA", SIZE)
        ImageDraw.Draw(layer).rounded_rectangle(box, 44, fill=paint)
        im.alpha_composite(layer)
    d = ImageDraw.Draw(im)
    d.ellipse(GLASS_RING, outline="white", width=8)
    save(im, "06-glass-card-overlap")


def stroke():
    im, d = canvas()
    for box, start, end, paint, width in (OUTER_ARC, *INNER_ARCS):
        d.arc(box, start, end, fill=paint, width=width)
    d.line(TRACE, fill=CORAL, width=4)
    for x, end in TICKS:
        d.line((x, 513, x, end), fill=INK, width=2)
    save(im, "07-stroke-write-on")


def pattern():
    im, d = canvas(INK)
    for row in range(5):
        for col in range(9):
            if (row, col) in {(1, 6), (3, 2)}:
                continue
            x, y = 119+98*col, 109+88*row
            if (row, col) == (2, 4):
                d.ellipse((x-19, y-19, x+19, y+19), fill=PAPER)
            else:
                d.polygon([(x, y-22), (x+22, y), (x, y+22), (x-22, y)],
                          fill=(GOLD, TEAL, CORAL, BLUE)[(row+col)%4])
    save(im, "08-particle-grid")


def rig():
    im, d = canvas()
    # 球与挥动手臂相叠，肢体有可见关节点。
    for points, color in [([(499, 351), (423, 425), (331, 434)], BLUE),
                          ([(540, 353), (620, 401), (654, 474)], TEAL),
                          ([(434, 230), (345, 265), (302, 185)], TEAL),
                          ([(573, 229), (655, 193), (717, 229)], BLUE)]:
        d.line(points, fill=color, width=36, joint="curve")
        for x,y in points[1:]:
            d.ellipse((x-20,y-20,x+20,y+20), fill=color)
        x,y=points[1]
        d.ellipse((x-9,y-9,x+9,y+9), fill=GOLD)
    d.rounded_rectangle((426, 193, 588, 375), 47, fill=INK)
    d.ellipse((451, 77, 562, 188), fill=GOLD)
    d.rectangle((473, 115, 540, 133), fill=INK)
    d.ellipse((699, 169, 824, 294), fill=CORAL)
    d.arc((699, 169, 824, 294), 215, 310, fill=PAPER, width=6)
    save(im, "09-character-rig")


def city():
    im, d = canvas("#17284a")
    d.ellipse((780, 39, 885, 144), fill=GOLD)
    d.polygon([(0, 323), (209, 117), (432, 324), (667, 146), (1024, 361)], fill=BLUE)
    for i in range(22):
        x, top = i*46, 185+(i*53)%154
        d.rectangle((x, top, x+39, 447), fill=(INK, "#315d79", "#294660")[i%3])
        for wx in range(x+6, x+37, 9):
            for wy in range(top+12, 432, 18):
                if (wx+wy+i)%9<6:
                    d.rectangle((wx, wy, wx+4, wy+8), fill=GOLD if i%2 else "#b9deda")
    d.polygon([(0, 447), (1024, 437), (1024, 576), (0, 576)], fill="#121c34")
    for i, color in enumerate((CORAL, GOLD, TEAL, "#eda381", "#acdbd6")):
        y = 456+i*21
        d.line([(0, y+18), (482, y+14), (702, y), (1024, y-6)], fill=color, width=4+i)
    d.rectangle((810, 336, 910, 356), fill=TEAL)
    text(d, (860, 346), "STAGE 07", 14, PAPER)
    save(im, "10-city-parallax")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for draw_case in (logo, title, chart, connectors, gradient, alpha, stroke, pattern, rig, city):
        draw_case()
