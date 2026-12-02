"""[INPUT] 两端同图视觉证据、同一 SVG 教师前缀、原始 BF16 权重。
[OUTPUT] CPU 中间量注入、真实单步跨 KV 分配边界的误差。
[POS] parity 中用于定位差异的控制实验。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_unlimited_svg.model import load_model
from mlx_unlimited_svg.preprocess import image_to_mlx, prepare_image, tokenize_multimodal_prompt

from compare import metrics
from protocol import save_json

ROOT = Path(__file__).resolve().parent


def main():
    cpu = np.load(ROOT/"evidence/cpu/vision.npz")
    native = np.load(ROOT/"evidence/mlx/vision.npz")
    config = json.loads((ROOT/"evidence/mlx/decoder.json").read_text())
    vinfo = json.loads((ROOT/"evidence/mlx/vision.json").read_text())
    model, tokenizer, _, _ = load_model(str(ROOT.parent/"model"),quant="bf16")
    body = model.model
    pixels = image_to_mlx(prepare_image(vinfo["image"]),dtype=mx.bfloat16)
    sam = mx.array(cpu["sam_model"]).astype(mx.bfloat16)
    clip_from_cpu_sam = body.vision_model(pixels,sam)
    clip = mx.array(cpu["vision_model"]).astype(mx.bfloat16)
    proj_from_cpu = body.projector(mx.concatenate([clip[:,1:],sam.reshape(1,-1,sam.shape[-1])],axis=-1))
    result = {
        "clip_native":metrics(cpu["vision_model"],native["vision_model"]),
        "clip_with_cpu_sam":metrics(cpu["vision_model"],np.asarray(clip_from_cpu_sam.astype(mx.float32))),
        "projector_native":metrics(cpu["projector"],native["projector"]),
        "projector_with_cpu_inputs":metrics(cpu["projector"],np.asarray(proj_from_cpu.astype(mx.float32))),
    }
    ids, mask, _=tokenize_multimodal_prompt(tokenizer)
    initial=body.build_inputs_embeds(mx.array([ids],dtype=mx.int32),np.asarray(mask),
        mx.array(native["visual"]).astype(mx.bfloat16))
    teacher_path=ROOT.parent/"acceptance/inputs/official-city.svg"
    teacher=tokenizer.encode(teacher_path.read_text(),add_special_tokens=False).ids[:config["limit"]]
    emb=mx.concatenate([initial,body.embed_tokens(mx.array([teacher],dtype=mx.int32))],axis=1)
    full=body.forward_decoder(inputs_embeds=emb)
    result["boundaries"]=[]
    for boundary in (1280,11008):
        cache=model.make_cache()
        h=body.forward_decoder(inputs_embeds=emb[:,:boundary-1],cache=cache)
        for context in range(boundary-1,boundary+2):
            if context!=boundary-1:
                h=body.forward_decoder(input_ids=mx.array([[teacher[context-len(ids)-1]]],dtype=mx.int32),cache=cache)
            cached=np.asarray(model.lm_head(h[:,-1]).astype(mx.float32))[0]
            reference=np.asarray(model.lm_head(full[:,context-1]).astype(mx.float32))[0]
            result["boundaries"].append({"absolute_context":context,"svg_prefix":context-len(ids),
                "cache_offsets":[c.offset for c in cache],"allocated":cache[0].keys.shape[2],
                "cached_top1":int(cached.argmax()),"uncached_top1":int(reference.argmax()),
                **metrics(reference,cached)})
        del h,cache
    save_json(ROOT/"evidence/stage-and-cache-controls.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
