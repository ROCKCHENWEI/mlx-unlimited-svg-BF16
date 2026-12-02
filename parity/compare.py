"""[INPUT] 两种后端独立保存的数值与候选排名。
[OUTPUT] 可逐项核查的 JSON 及中文验收报告。
[POS] parity 的证据汇总。所有指标只在同一输入与前缀上计算。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import argparse
import json
from pathlib import Path

import numpy as np

from protocol import save_json, visual_fingerprint

ROOT = Path(__file__).resolve().parent


def load_json(path):
    return json.loads(path.read_text())


def metrics(a,b):
    a = np.asarray(a,dtype=np.float64)
    b = np.asarray(b,dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("张量维度或有限性异常")
    a,b=a.ravel(),b.ravel()
    d=a-b
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    if norm == 0:
        raise ValueError("零范数没有定义余弦相似度")
    return {"cosine":float(np.clip(np.dot(a,b)/norm,-1.0,1.0)),
            "rmse":float(np.sqrt(np.mean(d*d))), "max_abs":float(np.max(np.abs(d))),
            "mean_abs":float(np.mean(np.abs(d)))}


def verify_sample_rows(data, positions):
    for p in positions:
        row=data[str(p)]
        if row.shape!=(129280,) or not np.isfinite(row).all():
            raise ValueError(f"位置 {p} 的词表张量异常")
        # 稳定全排序独立校对两端使用 argmax 所报告的逐行结果。
        ranked=np.argsort(-row,kind="stable")[:2]
        if not np.array_equal(ranked,data["top2_ids"][p]) or not np.array_equal(row[ranked],data["top2_values"][p]):
            raise ValueError(f"位置 {p} 的归档排名与原始 logits 不一致")
    return len(positions)


def rankings(a,b):
    ai,bi = a["top2_ids"],b["top2_ids"]
    av,bv = a["top2_values"],b["top2_values"]
    if ai.shape != bi.shape or ai.shape != av.shape or ai.shape != bv.shape or ai.shape[1] != 2:
        raise ValueError("两端排名形状不一致")
    for ids, scores in [(ai,av),(bi,bv)]:
        if (not np.isfinite(scores).all() or (scores[:,0]<scores[:,1]).any()
                or (ids[:,0]==ids[:,1]).any() or np.min(ids)<0 or np.max(ids)>=129280):
            raise ValueError("证据包含无效的排名或分数")
    gap_a=av[:,0]-av[:,1]
    gap_b=bv[:,0]-bv[:,1]
    diff=ai[:,0]!=bi[:,0]
    positions=np.flatnonzero(diff)
    def record(x):
        i=int(x)
        return {"position":i,"cpu_ids":ai[i].tolist(),"mlx_ids":bi[i].tolist(),
            "cpu_scores":av[i].tolist(),"mlx_scores":bv[i].tolist(),
            "cpu_margin":float(gap_a[i]),"mlx_margin":float(gap_b[i])}
    bands={}
    for threshold in (0,.25,.5,1,2,4):
        both=(gap_a>=threshold)&(gap_b>=threshold)
        inds=np.flatnonzero(both&diff)
        bands[str(threshold)]={"eligible":int(both.sum()),"disagreements":len(inds),
            "first":record(inds[0]) if len(inds) else None}
    worst = positions[np.argmax(np.minimum(gap_a[positions],gap_b[positions]))] if len(positions) else None
    return {"positions":len(ai),"matches":int((~diff).sum()),
        "first_mismatch":record(positions[0]) if len(positions) else None,
        "largest_two_sided_mismatch":record(worst) if worst is not None else None,
        "gaps_at_least":bands,
        "cpu_top1_in_mlx_top2":int(np.any(ai[:,:1]==bi,axis=1).sum()),
        "mlx_top1_in_cpu_top2":int(np.any(bi[:,:1]==ai,axis=1).sum()),
        "last":record(len(ai)-1)}


def compare(cpu,mlx,withvision):
    cp=load_json(cpu/"decoder.json"); mp=load_json(mlx/"decoder.json")
    for k in ("teacher_sha256","teacher_ids_sha256","limit","chunk"):
        if cp[k]!=mp[k]: raise ValueError(f"教师条件不一致 {k}")
    result={"config":cp}
    if not withvision:
        binding=load_json(mlx/"injection-binding.json")
        with np.load(cpu/"vision.npz") as archived:
            visual=archived["visual"]
            if visual_fingerprint(visual)!=binding["visual_sha256"] or list(visual.shape)!=binding["shape"]:
                raise ValueError("注入张量与 CPU 基准输入不同")
        if binding["method"]=="replayed_archived_step0":
            with np.load(mlx/"decoder.npz") as stored:
                if visual_fingerprint(stored["0"])!=binding["step0_sha256"]:
                    raise ValueError("历史注入验证与当前归档首步 logits 不匹配")
        result["injected_cpu_vision"]=binding

    with np.load(cpu/"decoder.npz") as a, np.load(mlx/"decoder.npz") as b:
        result["ranking_audit"]={"cpu":verify_sample_rows(a,cp["checkpoints"]),
            "mlx":verify_sample_rows(b,mp["checkpoints"])}
        result["teacher_forced"]=rankings(a,b)
        result["mlxcpu"]={}
        result["cache"]={"cpu_at_32":metrics(a["32"],a["uncached32"]), "mlx_at":{}}
        for i,p in enumerate(mp["checkpoints"]):
            row=b[str(p)]
            u=b["uncached"][i]
            cr={"cached_top1":int(np.argmax(row)),"uncached_top1":int(np.argmax(u)),**metrics(row,u)}
            result["cache"]["mlx_at"][str(p)]=cr
            if p not in cp["checkpoints"]:
                continue
            ref=a[str(p)]
            score_a=a["top2_values"][p];score_b=b["top2_values"][p]
            result["mlxcpu"][str(p)]={"cpu_top2":a["top2_ids"][p].tolist(),
                "mlx_top2":b["top2_ids"][p].tolist(),"cpu_margin":float(score_a[0]-score_a[1]),
                "mlx_margin":float(score_b[0]-score_b[1]),**metrics(ref,row)}
    if withvision:
        cv=load_json(cpu/"vision.json");mv=load_json(mlx/"vision.json")
        result["input"]={k:cv[k]==mv[k] for k in ("input_sha256","rgb_sha256","normalized_bf16_nhwc_sha256","prompt_ids","visual_shape","normalized_shape")}
        if not all(result["input"].values()): raise ValueError("前处理或 token 未对齐")
        with np.load(cpu/"vision.npz") as a, np.load(mlx/"vision.npz") as b:
            with np.load(cpu/"decoder.npz") as dc:
                result["cpu_entrypoint_closure"]=metrics(a["step0_via_official_forward"],dc["0"])
            result["vision"]={k:{"shape":list(a[k].shape),**metrics(a[k],b[k])} for k in a.files}
    cg=load_json(cpu/"greedy.json")["top2"];mg=load_json(mlx/"greedy.json")["top2"]
    matches=next((i for i,(x,y) in enumerate(zip(cg,mg)) if x[0]!=y[0]),min(len(cg),len(mg)))
    result["free"]={"cpu_limit":load_json(cpu/"greedy.json")["limit"],"mlx_limit":load_json(mlx/"greedy.json")["limit"],"cpu_tokens":len(cg),"mlx_tokens":len(mg),"common_prefix":matches,
        "cpu_first_difference":cg[matches] if matches<len(cg) else None,
        "mlx_first_difference":mg[matches] if matches<len(mg) else None}
    return result


def table(rows):
    return ["| 阶段 | 余弦相似度 | RMSE | 最大绝对误差 |","|---|---:|---:|---:|",
        *[f"| {name} | {x['cosine']:.8f} | {x['rmse']:.6f} | {x['max_abs']:.6f} |" for name,x in rows]]


def report(r):
    tf=r["teacher_forced"]; f=r["free"]; cache=r["cache"]["mlx_at"]
    max_cache=max(cache.values(),key=lambda x:x["rmse"])
    lines=["# CPU BF16 与 M5 MLX 数值对照","",
        f"本机两端的图像与提示输入校对通过。两种解码路径完成 {tf['positions']:,} 次共同上下文预测并留存全部位置的前二候选。CPU 与 MLX 各 {r['ranking_audit']['cpu']}、{r['ranking_audit']['mlx']} 个采样点的全词表稳定排序与归档候选逐项一致。下文给出长前缀、缓存及后端数值差异的适用边界。","",
        f"同一份百度 BF16 权重，教师文本取自 {Path(r['config']['prefix_source']).name}。CPU 使用 PyTorch 2.6.0 和 Transformers 4.46.3 的 eager 路径；MLX 使用 M5 GPU。原图、归一化 BF16 像素、1057 个视觉占位与完整 1060 个输入 token 均逐项校对。","",
        "CPU 保留官方视觉模型和语言层。在视觉前向中，临时将强制 CUDA 的 mask 放回 CPU。解码复用该前向产生的视觉嵌入。模型采用 eval 和 BF16。CPU 缺少 NVIDIA CUDA autocast 及其内核，本文测量此 CPU 参照与 Metal 的数值关系。","",
        "## 视觉阶段","",*table([(k,r["vision"][k]) for k in ["sam_model","vision_model","projector","visual","step0_via_official_forward"]]),"",
        "## 固定前缀与自由生成","",
        f"教师前缀取自所列 SVG 的前 {r['config']['limit']:,} 个输出 token。预测位置按已输入的 SVG token 数计数。两个后端在 {tf['positions']:,} 个位置中有 {tf['matches']:,} 个首选 token 相同。每个位置均保存排名前二的 token 和 logits。前 32 步逐 token 推进，后续每块 {r['config']['chunk']} 个。",""]
    if tf["first_mismatch"]:
        z=tf["first_mismatch"];lines += [f"教师强制在位置 {z['position']} 首次出现首选分歧。CPU 与 MLX 的前二间隙分别为 {z['cpu_margin']:.4f} 和 {z['mlx_margin']:.4f} logits。",""]
    lines += ["| 最低双边前二间隙 | 符合位置 | 首选分歧 |","|---|---:|---:|",
        *[f"| {g} | {x['eligible']} | {x['disagreements']} |" for g,x in tf["gaps_at_least"].items()],"",
        f"两端独立贪心解码，CPU 与 MLX 上限分别为 {f['cpu_limit']}、{f['mlx_limit']} 个新 token，在起始的 {f['common_prefix']} 个 token 上一致。分歧后的自由生成已进入不同上下文。","",
        "| 已输入 SVG token | CPU / MLX 首选 ID | CPU / MLX 前二间隙 | 余弦相似度 | RMSE | 最大绝对误差 |","|---:|---|---|---:|---:|---:|"]
    for p in [0,1,16,32,256,1024,4096,8192,10000,r["config"]["limit"]]:
        v=r["mlxcpu"].get(str(p))
        if v: lines.append(f"| {p} | {v['cpu_top2'][0]} / {v['mlx_top2'][0]} | {v['cpu_margin']:.3f} / {v['mlx_margin']:.3f} | {v['cosine']:.8f} | {v['rmse']:.6f} | {v['max_abs']:.4f} |")
    lines += ["","## KV 缓存","",f"MLX 从零重算完整 {r['config']['limit']+1060:,} 位置的无缓存前向，与缓存路径比较 {len(cache)} 个采样位置；其中 {sum(x['cached_top1']==x['uncached_top1'] for x in cache.values())} 个首选一致。采样点最大 RMSE 为 {max_cache['rmse']:.6f}。CPU 在短前缀第 32 步另做无缓存前向。","",
        *table([("CPU 缓存 / 无缓存，第 32 步",r["cache"]["cpu_at_32"]),("MLX 缓存 / 无缓存，最终位置",cache[str(r["config"]["limit"])])]),"",
        "所有采样位置的全词表误差和前二间隙见同目录 comparison.json。上述长前缀测试证明两端实际消费了同一份长上下文；自然生成完整长 SVG 的内容与速度另见自由生成验收。"]
    if "mixed" in r:
        m=r["mixed"]; same=m["teacher_forced"]; s=tf["gaps_at_least"]["2"]; t=same["gaps_at_least"]["2"]
        lines.extend(["","## 误差定位","",
            f"将同一 CPU 视觉向量交给 MLX 解码器，固定前缀首选相同 {same['matches']:,}/{same['positions']:,}。原生 MLX 在双边前二间隙至少 2 logits 的 {s['eligible']:,} 个位置出现 {s['disagreements']} 次分歧；相同视觉张量下为 {t['disagreements']}/{t['eligible']:,}。模型运行时给出的前二间隙用来定位候选不稳定的位置。",
            f"CPU 官方视觉前向与离线复用其视觉向量的 CPU 解码首步全词表 RMSE 为 {r['cpu_entrypoint_closure']['rmse']:.8f}。"])
    if "stage_controls" in r:
        c=r["stage_controls"]; b=c["boundaries"]
        lines.extend(["",
            f"向 MLX CLIP 提供 CPU SAM 的张量，CLIP 对 CPU 的 RMSE 从 {c['clip_native']['rmse']:.6f} 降至 {c['clip_with_cpu_sam']['rmse']:.6f}。向 MLX 投影器注入两路 CPU 输入，投影器 RMSE 从 {c['projector_native']['rmse']:.6f} 降至 {c['projector_with_cpu_inputs']['rmse']:.8f}。这些控制分别固定了各级算子的输入。",
            f"从绝对长度 1,279 和 11,007 开始逐 token 跨越两次 KV 缓存容量边界，六个观测点中有 {sum(z['cached_top1']==z['uncached_top1'] for z in b)} 个首选与完整前缀重算一致。"])
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mlx",type=Path,default=ROOT/"evidence/mlx")
    parser.add_argument("--cpu",type=Path,default=ROOT/"evidence/cpu")
    parser.add_argument("--out",type=Path,default=ROOT)
    parser.add_argument("--cpu-vision",action="store_true")
    parser.add_argument("--mixed",type=Path)
    parser.add_argument("--controls",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=compare(args.cpu,args.mlx,not args.cpu_vision)
    if args.mixed:
        mixed=compare(args.cpu,args.mixed,False)
        data["mixed"]={k:mixed[k] for k in ["teacher_forced","free","injected_cpu_vision","mlxcpu"]}
    if args.controls:
        data["stage_controls"]=load_json(args.controls)
    save_json(args.out/"comparison.json",data)
    if not args.cpu_vision:
        (args.out/"report.md").write_text(report(data))
    print(json.dumps({k:data[k] for k in ["teacher_forced","free"]},ensure_ascii=False,indent=2))
