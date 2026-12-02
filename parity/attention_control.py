"""[INPUT] 第八层完整 CPU 边界张量与位置 88、241。
[OUTPUT] 固定旋转后 Q/K/V 的 attention 内核对照和固定 MLP 入口的结果。
[POS] parity 的算子控制，解耦视觉、语言历史、投影和注意力实现。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import argparse
import math
from pathlib import Path
import numpy as np
from protocol import save_arrays,save_json

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"evidence/01-logo/gap-layers"
P=[1060-1+88,1060-1+241]


def cpu_control(x):
    import torch
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    from probe_cpu import load_reference
    torch.set_num_threads(6)
    layer=load_reference(ROOT.parent/"model").model.layers[7]
    a=layer.self_attn
    h=torch.from_numpy(x).bfloat16()
    n=h.shape[1]
    with torch.inference_mode():
        y=layer.input_layernorm(h)
        def proj(op):
            return op(y).reshape(1,n,10,128).transpose(1,2)
        q,k,v=map(proj,[a.q_proj,a.k_proj,a.v_proj])
        cosine,sine=a.rotary_emb(v,torch.arange(n)[None,:])
        q,k=apply_rotary_pos_emb(q,k,cosine,sine)
        logits=(q@k.transpose(-1,-2))/math.sqrt(128)
        mask=torch.arange(n)[None,:] > torch.arange(n)[:,None]
        weights=torch.softmax(logits.masked_fill(mask,torch.finfo(logits.dtype).min),dim=-1,dtype=torch.float32).to(v.dtype)
        raw=weights@v
        attn=a.o_proj(raw.transpose(1,2).reshape(1,n,1280))
        mi=layer.post_attention_layernorm(h+attn)
        mlp=layer.mlp(mi)
        data={"q":q[:,:,P],"k":k,"v":v,"raw":raw[:,:,P], "attn":attn[:,P],
              "mlp_input":mi[:,P],"mlp":mlp[:,P]}
        save_arrays(OUT/"cpu-attention-inputs.npz",**{k:t.float().numpy() for k,t in data.items()})


def mlx_control(x):
    import mlx.core as mx
    from mlx_unlimited_svg.model import load_model
    from compare import metrics
    m,_,_,_=load_model(str(ROOT.parent/"model"),quant="bf16")
    l=m.model.layers[7];a=l.self_attn
    h=mx.array(x).astype(mx.bfloat16); n=h.shape[1]; y=l.input_layernorm(h)
    def proj(op):
        return op(y).reshape(1,n,10,128).transpose(0,2,1,3)
    q,k,v=map(proj,[a.q_proj,a.k_proj,a.v_proj])
    q=a.rope(q,offset=0)[:,:,mx.array(P)];k=a.rope(k,offset=0)
    allow=mx.arange(n)[None,:] <= mx.array(P)[:,None]
    additive=mx.where(allow,0.0,-float("inf")).astype(mx.bfloat16)
    out={}
    with np.load(OUT/"cpu-attention-inputs.npz") as cpu:
        def bf(name):return mx.array(cpu[name]).astype(mx.bfloat16)
        for source,qs,ks,vs in [("own_qkv",q,k,v),("fixed_cpu_qkv",bf("q"),bf("k"),bf("v"))]:
            for mode in ["fused","explicit_bf16"]:
                if mode=="fused":
                    raw=mx.fast.scaled_dot_product_attention(qs,ks,vs,scale=128**-.5,mask=additive)
                else:
                    scores=mx.matmul(qs,ks.swapaxes(-1,-2)).astype(mx.bfloat16)
                    scores=(scores/math.sqrt(128)).astype(mx.bfloat16)
                    prob=mx.softmax((scores+additive).astype(mx.float32),axis=-1).astype(mx.bfloat16)
                    raw=mx.matmul(prob,vs).astype(mx.bfloat16)
                val=a.o_proj(raw.transpose(0,2,1,3).reshape(1,2,1280))
                for i,idx in enumerate([88,241]):
                    out.setdefault(str(idx),{})[source+"_"+mode]=metrics(np.asarray(val[0,i].astype(mx.float32)),cpu["attn"][0,i])
        mlp=l.mlp(bf("mlp_input"))
        for i,idx in enumerate([88,241]):
            out[str(idx)]["mlp_fixed_cpu_input"]=metrics(cpu["mlp"][0,i],np.asarray(mlp[0,i].astype(mx.float32)))
        with np.load(OUT/"cpu-layer8-boundary.npz") as baseline:
            for i,idx in enumerate([88,241]):
                out[str(idx)]["cpu_reconstruction_max_abs"]=float(np.abs(cpu["attn"][0,i]-baseline["attention"][i]).max())
        save_json(OUT/"attention-control.json",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("backend",choices=["cpu","mlx"])
    args=parser.parse_args()
    with np.load(OUT/"cpu-layer8-boundary.npz") as data:
        (cpu_control if args.backend=="cpu" else mlx_control)(data["input"])
