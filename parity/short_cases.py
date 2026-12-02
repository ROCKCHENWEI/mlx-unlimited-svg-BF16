"""[INPUT] 标志和中文图表的独立 CPU / Metal 证据、原图。
[OUTPUT] 完整自由生成 SVG、前缀对照指标以及配色和文字核对。
[POS] parity 的短输出验收，使用 MLX 自由生成文本作为两端公共参考。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
from collections import Counter
import hashlib
import json
import re
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image

from compare import compare, load_json
from protocol import save_json

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "01-logo": ["PRISM LAB"],
    "02-zh-chart": ["镜头素材统计","街景","人物","图标","83","56","29"],
}
COLORS = {"01-logo":["#183058","#eb5c40"],"02-zh-chart":["#0f6370","#376fa0","#b6603e"]}


def delta(a,b):
    return sum((int(a[x:x+2],16)-int(b[x:x+2],16))**2 for x in (1,3,5))**0.5


def parse_output(directory, name):
    info=load_json(directory/"greedy.json")
    sequence=[r[0] for r in info["top2"]]
    raw=info["text"].removesuffix("<｜end▁of▁sentence｜>").strip()
    result={"tokens_including_eos":len(sequence),"eos":sequence[-1]==1,
        "raw_sha256":hashlib.sha256(raw.encode()).hexdigest()}
    try:
        svg=ElementTree.fromstring(raw)
    except ElementTree.ParseError as error:
        result.update(valid=False,error=str(error))
        return result
    if svg.tag.rsplit("}",1)[-1]!="svg":
        raise ValueError("根标签不是 SVG")
    path=directory/"free.svg"
    path.write_text(raw+"\n")
    texts=["".join(n.itertext()).strip() for n in svg.iter() if n.tag.rsplit("}",1)[-1]=="text"]
    appearance=[n.get(k,"").lower() for n in svg.iter() for k in ("fill","stroke","stop-color")]
    colors=list(dict.fromkeys(v for v in appearance if re.fullmatch(r"#[0-9a-f]{6}",v)))
    nearest={}
    for swatch in COLORS[name]:
        if colors:
            chosen=min(colors,key=lambda c:delta(c,swatch))
            nearest[swatch]={"svg":chosen,"rgb_euclidean":round(delta(swatch,chosen),3)}
    result.update(valid=True,svg_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),text=texts,expected_missing=[x for x in EXPECTED[name] if x not in texts],
        literal_svg_colors=colors,nearest_declared_color=nearest)
    return result


def run_case(name):
    directory=ROOT/"evidence"/name
    cpu,mlx=(directory/b for b in ("cpu","mlx"))
    compare_result=compare(cpu,mlx,True)
    save_json(directory/"comparison.json",compare_result)
    im=Image.open(ROOT.parent/"acceptance/inputs"/(name+".png")).convert("RGBA")
    source=Counter("#%02x%02x%02x"%(r,g,b) for r,g,b,a in im.get_flattened_data() if a==255)
    result={"source_color_opaque_pixel_counts":{c:source[c] for c in COLORS[name]},
        "teacher":"当前 MLX 冷启动生成 SVG，在同一上下文比较后端",
        "cpu":parse_output(cpu,name),"mlx":parse_output(mlx,name),
        "teacher_forced":compare_result["teacher_forced"],"free":compare_result["free"]}
    save_json(directory/"facts.json",result)
    return result


if __name__=="__main__":
    import sys
    names=sys.argv[1:] or list(EXPECTED)
    rows=[]
    for name in names:
        r=run_case(name)
        print(name,json.dumps(r,ensure_ascii=False,indent=2))
        rows.append((name,r))
    if len(names)==2:
        lines=["# 标志和中文图表的 CPU 与 MLX 对照","",
            "两端各自使用同一份百度原始权重做 2048 视觉编码。为比较不同后端在完全相同文本上的预测，用 MLX 冷启动的 SVG 作为共同教师前缀。自由生成则由两端从第一个 token 独立贪心解码，遇 EOS 停止，上限 768。","",
            "| 样本 | 固定前缀首选相同 / 位置数 | 自由生成共同起始 token | CPU / MLX XML 有效 | CPU / MLX 自由输出 token 数（含 EOS） |",
            "|---|---:|---:|---|---:|"]
        for name,r in rows:
            a,b=r["cpu"],r["mlx"]; t=r["teacher_forced"]
            lines.append(f"| {name} | {t['matches']} / {t['positions']} | {r['free']['common_prefix']} | {a['valid']} / {b['valid']} | {a['tokens_including_eos']} / {b['tokens_including_eos']} |")
        lines+=["","## 文字与色值","",
            "原图的颜色来自完全不透明的像素。下表将原图色值与生成 SVG 中最接近的显式填色、描边或渐变色比较，按 sRGB 三通道欧氏距离选取。此项只比较调色板。文件中的文字按 XML text 元素提取。","",
            "| 样本 | 原图颜色 | CPU 最近 SVG 色 | MLX 最近 SVG 色 |","|---|---|---|---|"]
        for name,r in rows:
            for color in COLORS[name]:
                cols=[r[b].get("nearest_declared_color",{}).get(color,{}).get("svg","—") for b in ["cpu","mlx"]]
                lines.append(f"| {name} | {color} | {cols[0]} | {cols[1]} |")
        lines+=[""]
        for name,r in rows:
            for backend in ("cpu","mlx"):
                lines.append(f"- {name} {backend.upper()} 文字为 {'、'.join(r[backend].get('text',[]))}。")
        lines+=["","每个样本的 comparison.json 保存各阶段误差、逐位置前二间隙及首个分歧，facts.json 保存 XML、颜色、文字以及来源摘要。"]
        diag=ROOT/"evidence/01-logo/gap-layers"
        if (diag/"attention-control.json").exists():
            from tokenizers import Tokenizer
            tokenizer=Tokenizer.from_file(str(ROOT.parent/"model/tokenizer.json"))
            layer=load_json(diag/"comparison.json")
            attn=load_json(diag/"attention-control.json")
            lines += ["","## 两处坐标的误差来源","",
                "两端使用同一张量的 CPU 视觉前缀，在关闭 KV 缓存后重算完整序列。下表列出同一语言层输入下的控制结果。注意力的两列还固定了旋转后的 Q、K、V。CPU 手动重算的注意力输出与官方模块逐元素相等。","",
                "| 教师位置 | CPU / MLX 下一个坐标词 | 融合注意力 RMSE | 显式 BF16 注意力 RMSE | 固定 MLP 输入的 RMSE |",
                "|---:|---|---:|---:|---:|"]
            for pos,record in layer.items():
                a=attn[pos]
                winners=[tokenizer.decode([record[key]],skip_special_tokens=False) for key in ["cpu_top1","mlx_top1"]]
                lines.append(f"| {pos} | {' / '.join(winners)} | {a['fixed_cpu_qkv_fused']['rmse']:.6f} | {a['fixed_cpu_qkv_explicit_bf16']['rmse']:.6f} | {a['mlp_fixed_cpu_input']['rmse']:.6f} |")
            lines += ["","在这两个位置，显式复现 CPU eager 的计算顺序和中间 BF16 舍入，明显缩小了第八层注意力误差。此实验同时改变内核与运算顺序，不能区分每项的贡献。生产仍使用融合内核。相同 CPU 视觉下，两端的最终候选分歧仍可出现。此项控制针对上述两处坐标。"]
        (ROOT/"short-cases.md").write_text("\n".join(lines)+"\n")
