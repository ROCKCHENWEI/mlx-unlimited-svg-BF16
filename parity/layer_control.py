"""[INPUT] 标志的同一 CPU 视觉、教师前缀和第八层边界。
[OUTPUT] 该层 attention / MLP 的原生与固定输入误差。
[POS] parity 将语言侧差异细分至层内计算，复用 gap_layers 的检查位置。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from protocol import save_arrays, save_json

ROOT=Path(__file__).resolve().parent
CASE=ROOT/"evidence/01-logo"
OUT=CASE/"gap-layers"
POSITIONS=np.asarray([88,241])
LAYER=7


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("backend",choices=["cpu","mlx"])
    args=parser.parse_args()
    init=json.loads((CASE/"cpu/vision.json").read_text())["prompt_ids"]
    tokenizer=Tokenizer.from_file(str(ROOT.parent/"model/tokenizer.json"))
    forced=tokenizer.encode((ROOT.parent/"acceptance/bench-m5/01-logo/cold/output.svg").read_text(),add_special_tokens=False).ids[:max(POSITIONS)]
    pos=len(init)-1+POSITIONS
    with np.load(CASE/"cpu/vision.npz") as source:
        visual=source["visual"]
    ids=init+forced
    if args.backend=="cpu":
        import torch
        from probe_cpu import load_reference
        torch.set_num_threads(6)
        model=load_reference(ROOT.parent/"model")
        body=model.model
        l=body.layers[LAYER]
        captured={}
        def input_hook(module,arguments):
            captured["input"]=arguments[0].float().numpy()
        def attention_hook(module,arguments,output):
            captured["attention"]=output[0][0,pos].float().numpy()
        def mlp_hook(module,arguments,output):
            captured["mlp"]=output[0,pos].float().numpy()
        handles=[l.register_forward_pre_hook(input_hook),l.self_attn.register_forward_hook(attention_hook),l.mlp.register_forward_hook(mlp_hook)]
        with torch.inference_mode():
            embeddings=body.embed_tokens(torch.tensor([ids]))
            embeddings[0,1:1+len(visual)]=torch.from_numpy(visual).to(torch.bfloat16)
            super(type(body),body).forward(inputs_embeds=embeddings,use_cache=False)
        for h in handles:h.remove()
        save_arrays(OUT/"cpu-layer8-boundary.npz",**captured)
        print("official inv_freq dtype",l.self_attn.rotary_emb.inv_freq.dtype,flush=True)
    else:
        import mlx.core as mx
        from mlx_unlimited_svg.model import load_model
        from compare import metrics
        model,_,_,_=load_model(str(ROOT.parent/"model"),quant="bf16")
        b=model.model
        mask=np.array([False]+[True]*len(visual)+[False]*(len(ids)-len(visual)-1))
        h=b.build_inputs_embeds(mx.array([ids],dtype=mx.int32),mask,mx.array(visual).astype(mx.bfloat16))
        for i in range(LAYER):h=b.layers[i](h,mask="causal",cache=None)
        layer=b.layers[LAYER]
        p=mx.array(pos,dtype=mx.int32)
        with np.load(OUT/"cpu-layer8-boundary.npz") as cpu:
            results={}
            for mode,x in [("native",h),("fixed_cpu_layer_input",mx.array(cpu["input"]).astype(mx.bfloat16))]:
                attn=layer.self_attn(layer.input_layernorm(x),mask="causal",cache=None)
                mlp=layer.mlp(layer.post_attention_layernorm(x+attn))
                for key,values in [("attention",attn),("mlp",mlp)]:
                    local=np.asarray(values[0,p].astype(mx.float32))
                    for i,token in enumerate(POSITIONS):
                        results.setdefault(str(token),{}).setdefault(mode,{})[key]=metrics(cpu[key][i],local[i])
            save_json(OUT/"layer8-control.json",results)


if __name__=="__main__":
    main()
