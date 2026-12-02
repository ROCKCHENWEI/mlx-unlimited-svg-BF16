"""[INPUT] 已固定的教师序列、CPU 视觉向量、待查的分歧位置。
[OUTPUT] 无缓存 logits、语言层隐藏态、相同位置各 MoE 层的路由专家。
[POS] parity 对较大排名分歧的定位实验。两端共用相同的视觉向量。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from protocol import save_arrays, save_json, visual_fingerprint

ROOT=Path(__file__).resolve().parent


def run_cpu(model_dir, init, forced, positions, visual):
    import torch
    from probe_cpu import load_reference
    torch.set_num_threads(6)
    body_model=load_reference(model_dir)
    body=body_model.model
    idx=[len(init)-1+p for p in positions]
    result={}
    hooks=[]
    for number,layer in enumerate(body.layers):
        if hasattr(layer.mlp,"gate"):
            def keep_gate(module,args,value,n=number):
                result[f"gate_{n}"]=np.sort(value[0][idx].numpy(),axis=-1)
            hooks.append(layer.mlp.gate.register_forward_hook(keep_gate))
    with torch.inference_mode():
        emb=body.embed_tokens(torch.tensor([init+forced]))
        emb[0,1:1+visual.shape[0]]=torch.from_numpy(visual).bfloat16()
        out=super(type(body),body).forward(inputs_embeds=emb,use_cache=False,output_hidden_states=True)
        for number,h in enumerate(out.hidden_states):
            result[f"hidden_{number}"]=h[0,idx].float().numpy()
        result["logits"]=body_model.lm_head(out[0][0,idx]).float().numpy()
    for handle in hooks:
        handle.remove()
    return result


def run_mlx(model_dir, init, forced, positions, visual):
    import mlx.core as mx
    from mlx_unlimited_svg.model import load_model
    model,_,_,_=load_model(str(model_dir),quant="bf16")
    body=model.model
    idx=mx.array([len(init)-1+p for p in positions])
    input_ids=mx.array([init+forced],dtype=mx.int32)
    mask=np.zeros(input_ids.shape[1],dtype=bool)
    mask[1:1+visual.shape[0]]=True
    h=body.build_inputs_embeds(input_ids,mask,mx.array(visual).astype(mx.bfloat16))
    result={}
    for number,layer in enumerate(body.layers):
        result[f"hidden_{number}"]=np.asarray(h[0,idx].astype(mx.float32))
        h=h+layer.self_attn(layer.input_layernorm(h),mask="causal",cache=None)
        transformed=layer.post_attention_layernorm(h)
        if hasattr(layer.mlp,"gate"):
            experts,_=layer.mlp.gate(transformed)
            result[f"gate_{number}"]=np.sort(np.asarray(experts[0,idx]),axis=-1)
        h=h+layer.mlp(transformed)
    h=body.norm(h)
    result[f"hidden_{len(body.layers)}"]=np.asarray(h[0,idx].astype(mx.float32))
    result["logits"]=np.asarray(model.lm_head(h[0,idx]).astype(mx.float32))
    return result


def main():
    from tokenizers import Tokenizer
    parser=argparse.ArgumentParser()
    parser.add_argument("backend",choices=["cpu","mlx","summary"])
    parser.add_argument("--case", default="01-logo")
    parser.add_argument("--positions",type=int,nargs="+",default=[88,241])
    args=parser.parse_args()
    case=ROOT/"evidence"/args.case
    output=case/"gap-layers"
    output.mkdir(exist_ok=True)
    positions=args.positions
    if args.backend=="summary":
        from compare import metrics
        configs=[json.loads((output/f"{backend}.json").read_text()) for backend in ["cpu","mlx"]]
        if configs[0]!=configs[1] or configs[0]["positions"]!=positions:
            raise ValueError("两端的视觉向量、位置或教师定义不同")
        result={}
        with np.load(output/"cpu.npz") as cp, np.load(output/"mlx.npz") as mp:
            for j,pos in enumerate(positions):
                cv,mv=cp["logits"][j],mp["logits"][j]
                record={"cpu_top1":int(cv.argmax()), "mlx_top1":int(mv.argmax()),
                    "logits":metrics(cv,mv),"hidden":{}, "router_overlap":{}}
                for k in cp.files:
                    if k.startswith("hidden_"):
                        record["hidden"][k]=metrics(cp[k][j],mp[k][j])
                    if k.startswith("gate_"):
                        record["router_overlap"][k]=len(set(cp[k][j])&set(mp[k][j]))
                result[str(pos)]=record
        save_json(output/"comparison.json",result)
        return
    model_dir=ROOT.parent/"model"
    tok=Tokenizer.from_file(str(model_dir/"tokenizer.json"))
    with np.load(case/"cpu"/"vision.npz") as data:
        v=data["visual"]
    cfg=json.loads((case/"cpu"/"vision.json").read_text())
    teacher=ROOT.parent/"acceptance/bench-m5"/args.case/"cold/output.svg"
    forced=tok.encode(teacher.read_text(),add_special_tokens=False).ids[:max(positions)]
    result=(run_cpu if args.backend=="cpu" else run_mlx)(model_dir,cfg["prompt_ids"],forced,positions,v)
    save_arrays(output/f"{args.backend}.npz",**result)
    save_json(output/f"{args.backend}.json",{"positions":positions,"cpu_visual_sha256":visual_fingerprint(v),
        "teacher":str(teacher),"all_prefix_ids_sha256":hashlib.sha256(np.asarray(cfg["prompt_ids"]+forced,dtype="<i4").tobytes()).hexdigest(),"cache":False,"full_context_length":len(cfg["prompt_ids"])+len(forced)})


if __name__=="__main__":
    main()
