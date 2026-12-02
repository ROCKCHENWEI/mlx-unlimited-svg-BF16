"""[INPUT] 原始 BF16 SVG、两个原底稿的共享几何与统一 MG 时间线。
[OUTPUT] 可编辑修复 SVG、修复前后对照和可复核的动画。
[POS] 展示后处理对透明层和逐笔路径的修复。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE))
import make_inputs as src

NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)
W, H = src.SIZE
FPS = 16
N = 64
CASES = ("06-glass-card-overlap", "07-stroke-write-on")


def element(parent, tag, **attrs):
    return ET.SubElement(parent, f"{{{NS}}}{tag}", {k.replace("_", "-"):str(v) for k,v in attrs.items()})


def root():
    return ET.Element(f"{{{NS}}}svg", {"width":str(W), "height":str(H), "viewBox":f"0 0 {W} {H}"})


def source_doc(name):
    svg = ET.parse(SUITE / "results" / name / "output.svg").getroot()
    # 原版输出为 1024²，取同一张横版底稿在官方补边中的位置。
    svg.attrib.update(width=str(W), height=str(H), viewBox=f"0 224 {W} {H}")
    return svg


def glass():
    svg = root()
    for name, (x0, y0, x1, y1), (r,g,b,a) in src.GLASS_CARDS:
        group = element(svg, "g", id=name)
        element(group, "rect", x=x0, y=y0, width=x1+1-x0, height=y1+1-y0,
                rx=44, fill=f"#{r:02x}{g:02x}{b:02x}", fill_opacity=f"{a/255:.9f}")
    x0, y0, x1, y1 = src.GLASS_RING
    element(group, "ellipse", id="band-circular-detail", cx=(x0+x1+1)/2, cy=(y0+y1+1)/2,
            rx=(x1-x0+1-8)/2, ry=(y1-y0+1-8)/2, fill="none", stroke="white", stroke_width=8)
    return svg


def trace():
    svg = root()
    element(svg, "rect", id="background", width=W, height=H, fill=src.PAPER)
    for index, (box, start, end, paint, width) in enumerate((src.OUTER_ARC,*src.INNER_ARCS)):
        x0,y0,x1,y1 = box
        cx,cy = (x0+x1+1)/2,(y0+y1+1)/2
        rx,ry = (x1+1-x0-width)/2,(y1+1-y0-width)/2
        angle = np.radians(np.linspace(start,end,1025))
        curve = np.column_stack((cx+rx*np.cos(angle),cy+ry*np.sin(angle)))
        length = np.linalg.norm(np.diff(curve, axis=0),axis=1).sum()
        a,b = curve[0],curve[-1]
        d = f"M{a[0]:.3f} {a[1]:.3f} A{rx:g} {ry:g} 0 {int(end-start>180)} 1 {b[0]:.3f} {b[1]:.3f}"
        add_stroke(svg, f"arc-{index+1:02d}", d, paint, width, length)
    first, *others = src.TRACE
    d = f"M{first[0]} {first[1]}" + "".join(f" L{x} {y}" for x,y in others)
    length = sum(math.dist(a,b) for a,b in zip(src.TRACE,src.TRACE[1:]))
    add_stroke(svg, "accent-trace", d, src.CORAL, 4, length)
    ticks = element(svg, "g", id="ticks")
    for i,(x,y_end) in enumerate(src.TICKS):
        add_stroke(ticks, f"tick-{i+1:02d}", f"M{x+.5:g} 513 L{x+.5:g} {y_end+1}", src.INK, 2, y_end+1-513)
    return svg


def add_stroke(svg, name, d, color, width, length):
    node = element(svg, "path", id=name, d=d, fill="none", stroke=color, stroke_width=width)
    node.set("data-length", f"{length:.5f}")
    return node


def nodes_by_id(svg):
    return {n.get("id"):n for n in svg.iter() if n.get("id")}


def ease(p):
    p = min(1,max(0,p))
    return p*p*(3-2*p)


def move_cards(svg, t, repaired):
    # 前卡向右上，竖带与白环向左下，后卡保持。
    f = ease((t-.4)/1.15) * (1-ease((t-2.55)/.9))
    nodes = nodes_by_id(svg)
    shifts = {"front-panel":(100,-36),"translucent-vertical-band":(-160,45)}
    if not repaired:
        shifts["band-circular-detail"] = shifts["translucent-vertical-band"]
    for name, (x,y) in shifts.items():
        nodes[name].set("transform", f"translate({x*f:.4f} {y*f:.4f})")


def original_length(d):
    # 原模型样本仅使用绝对 M / C / Z，M 后的坐标对为隐式 L。
    parts = iter(re.findall(r"[A-Za-z]|-?(?:\d*\.\d+|\d+)", d))
    current = start = None
    length, command = 0.0, None
    for part in parts:
        if part.isalpha():
            command = part
            if part == "Z":
                length += math.dist(current,start)
                continue
            part = next(parts)
        if command in ("M","L"):
            end = (float(part),float(next(parts)))
            if command == "M":
                start,command = end,"L"
            else:
                length += math.dist(current,end)
        elif command == "C":
            points = [float(part),*(float(next(parts)) for _ in range(5))]
            t = np.linspace(0,1,33)[:,None]
            p0 = np.asarray(current)
            p1,p2,p3 = np.asarray(points).reshape(3,2)
            curve = (1-t)**3*p0 + 3*(1-t)**2*t*p1 + 3*(1-t)*t*t*p2+t**3*p3
            length += np.linalg.norm(np.diff(curve,axis=0),axis=1).sum()
            end = p3
        else:
            raise ValueError(f"Unexpected original SVG path command: {command}")
        current = end
    return length


def reveal(node, t, start, span, length):
    progress = min(1,max(0,(t-start)/span))
    if progress == 0:
        node.set("opacity","0")
    elif progress < 1:
        node.set("stroke-dasharray", f"{length:.5f} {length:.5f}")
        node.set("stroke-dashoffset",f"{length*(1-progress):.5f}")


def draw_on(svg,t,repaired):
    if repaired:
        for node in svg.iter(f"{{{NS}}}path"):
            name = node.get("id")
            if name.startswith("arc-"):
                ix = int(name.rsplit("-",1)[1])-1
                start,span = ((.12,.70) if ix==0 else (.70+(ix-1)*.24,.39))
            elif name == "accent-trace":
                start,span = 2.29,.54
            else:
                start,span = 2.74+(int(name[-2:])-1)*.035,.14
            reveal(node,t,start,span,float(node.get("data-length")))
    else:
        nodes = nodes_by_id(svg)
        for index,node in enumerate(nodes["spiral"]):
            reveal(node,t,.12+index*.64,.71,original_length(node.get("d")))
        line = nodes["foreground-trace"][0]
        reveal(line,t,2.29,.54,original_length(line.get("d")))
        nodes["measurement-ticks"].set("opacity", f"{ease((t-2.74)/.70):.5f}")


def frame_svg(name,t,repaired):
    svg = (glass() if name==CASES[0] else trace()) if repaired else source_doc(name)
    if name == CASES[0]:
        move_cards(svg,t,repaired)
    else:
        draw_on(svg,t,repaired)
    return svg


def render(svg,path):
    source = path.with_suffix(".svg")
    ET.ElementTree(svg).write(source,encoding="utf-8",xml_declaration=True)
    subprocess.run(["/usr/bin/sips","-s","format","png",str(source),"--out",str(path)],
                   check=True, stdout=subprocess.DEVNULL)
    with Image.open(path) as image:
        return image.convert("RGBA")


def reference(name):
    with Image.open(SUITE / "inputs" / (name+".png")) as image:
        return image.convert("RGBA")


def checker():
    im = Image.new("RGBA",(W,H),"#233550")
    d = ImageDraw.Draw(im)
    for y in range(0,H,48):
        for x in range(0,W,48):
            if (x//48+y//48)%2:
                d.rectangle((x,y,x+47,y+47),fill="#365777")
    return im


def panel(image, background, size=(512,288)):
    backing = background.copy()
    backing.alpha_composite(image)
    return backing.convert("RGB").resize(size,Image.Resampling.LANCZOS)


def compose(images, headings, title, background):
    # 等大画板并排，使同一时刻的差异可见。
    gap, width = 12, 512
    canvas = Image.new("RGB",(len(images)*(width+gap)+gap,365),"#101f32")
    d = ImageDraw.Draw(canvas)
    d.text((gap,12),title,font=ImageFont.load_default(size=24),fill="#f7f0de")
    for index,(image,label) in enumerate(zip(images,headings,strict=True)):
        x = gap+index*(width+gap)
        d.text((x,48),label,font=ImageFont.load_default(size=15),fill="#91d9e7")
        canvas.paste(panel(image,background),(x,68))
    return canvas


def stroke_mask(image):
    data = np.asarray(image)
    rgb = data[:,:,:3].astype(np.int16)
    # 原图与修复图纸色相同。排除透明画板边缘。
    paper = np.array([int(src.PAPER[i:i+2],16) for i in (1,3,5)])
    foreground = (np.max(np.abs(rgb-paper),axis=2)>55)&(data[:,:,3]>128)
    return Image.fromarray(foreground.astype(np.uint8)*255)


def line_metrics(source,target):
    a,b = stroke_mask(source),stroke_mask(target)
    aa,bb = np.asarray(a)>0,np.asarray(b)>0
    ad,bd = np.asarray(a.filter(ImageFilter.MaxFilter(5)))>0,np.asarray(b.filter(ImageFilter.MaxFilter(5)))>0
    return {"source_pixels_with_target_within_2px":float(bd[aa].mean()),
            "target_pixels_with_source_within_2px":float(ad[bb].mean()),
            "rendered_ink_pixels":int(bb.sum())}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(name,out,tmp):
    out.mkdir()
    is_glass = name==CASES[0]
    orig, fixed = source_doc(name),(glass() if is_glass else trace())
    model_path = SUITE / "results" / name / "output.svg"
    model_sha = digest(model_path)
    ET.ElementTree(fixed).write(out/"repaired.svg",encoding="utf-8",xml_declaration=True)
    source = reference(name)
    before = render(orig,tmp/"before.png")
    after = render(fixed,tmp/"after.png")
    assert before.size==source.size==after.size
    title = "GLASS CARDS  /  ALPHA & OCCLUSION" if is_glass else "STROKE WRITE-ON  /  PATH TOPOLOGY"
    background = checker() if is_glass else Image.new("RGBA",(W,H),"#f7f0de")
    compose([source,before,after], ["SOURCE PNG","MODEL SVG","REPAIRED SVG"], title,background).save(out/"comparison.jpg",quality=92)
    metrics = {
        "fps":FPS, "sampled_frames":N, "duration_seconds":N/FPS,
        "input_sha256":digest(SUITE/"inputs"/(name+".png")), "model_svg_sha256":model_sha,
        "repaired_svg_sha256":digest(out/"repaired.svg"),
    }
    interior = [(24,24),(230,190),(760,360),(510,171),(520,471)]
    if is_glass:
        metrics["alpha_probes"] = [
            {"xy":xy,"source":source.getpixel(xy)[3],"model":before.getpixel(xy)[3],
             "repaired":after.getpixel(xy)[3]} for xy in interior
        ]
        assert all(abs(p["source"]-p["repaired"])<=1 for p in metrics["alpha_probes"])
        assert metrics["alpha_probes"][0]["model"]==255 and metrics["alpha_probes"][0]["repaired"]==0
    else:
        metrics["comparison_to_source"] = {"model":line_metrics(source,before),"repaired":line_metrics(source,after)}
        assert min(metrics["comparison_to_source"]["repaired"][key] for key in (
            "source_pixels_with_target_within_2px","target_pixels_with_source_within_2px"))>.94
        assert len(list(fixed.iter(f"{{{NS}}}path")))==26
        assert sum(n.get("id","").startswith("arc-") for n in fixed)==8

    def animate(index):
        time=index/FPS
        a=render(frame_svg(name,time,False),tmp/f"raw-{index}.png")
        b=render(frame_svg(name,time,True),tmp/f"fixed-{index}.png")
        return a,b

    with ThreadPoolExecutor(max_workers=4) as pool:
        rendered=list(pool.map(animate,range(N)))
    if is_glass:
        a,b=rendered[32]
        point=(402,431)
        metrics["moved_frame_probe"]={"t_seconds":2, "xy":point, "before_rgba":a.getpixel(point),"after_rgba":b.getpixel(point)}
        assert rendered[0][1].tobytes()==rendered[-1][1].tobytes()
        assert rendered[0][1].tobytes()!=b.tobytes()
        ring_top, old_ring_top = (352,321), (512,276)
        metrics["relocated_ring"] = {"xy":ring_top,"rgba":b.getpixel(ring_top),
                                     "previous_xy":old_ring_top,"previous_rgba_now":b.getpixel(old_ring_top)}
        assert b.getpixel(ring_top)==(255,255,255,255)
        assert b.getpixel(old_ring_top)!=(255,255,255,255)
    else:
        base=stroke_mask(rendered[0][1])
        assert base.getbbox() is None
        assert rendered[-1][1].tobytes()==after.tobytes()
        ink=[np.count_nonzero(np.asarray(stroke_mask(b))) for _,b in rendered]
        assert all(curr+1>=prev for prev,curr in zip(ink,ink[1:])), ink
        metrics["repaired_ink_checkpoints"]={str(i):int(ink[i]) for i in (0,8,20,36,48,63)}
    frames=[compose(pair, ["BEFORE  /  MODEL SVG","AFTER  /  REPAIRED SVG"], title,background) for pair in rendered]
    durations = [round((i+1)*1000/FPS)-round(i*1000/FPS) for i in range(N)]
    frames[0].save(out/"motion.webp",save_all=True,append_images=frames[1:],duration=durations,loop=0,
                   quality=86,method=4)
    for file, index in [("motion-detail.jpg",32 if is_glass else 30)]:
        frames[index].save(out/file,quality=92)
    with Image.open(out/"motion.webp") as clip:
        metrics["encoded_frames"]=clip.n_frames
    assert digest(model_path)==model_sha and metrics["encoded_frames"]>20
    (out/"checks.json").write_text(json.dumps(metrics,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    for name in CASES:
        with TemporaryDirectory() as folder:
            generate(name,args.output/name,Path(folder))


if __name__=="__main__":
    main()
