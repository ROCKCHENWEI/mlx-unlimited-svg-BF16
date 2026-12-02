"""[INPUT] 官方权重、运行时、图片、固定 SVG 文本，可选 CPU 视觉张量。
[OUTPUT] MLX 视觉张量、缓存/全前缀 logits 和逐位置排名。
[POS] parity 的 Metal 探针；使用生产运行时对象和模型权重。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import argparse
import hashlib
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_unlimited_svg.model import load_model
from mlx_unlimited_svg.preprocess import image_to_mlx, prepare_image, tokenize_multimodal_prompt

from protocol import checkpoints, save_arrays, save_json, token_plan, validate_plan, visual_fingerprint

ROOT = Path(__file__).resolve().parent.parent


def array(value):
    return np.asarray(value.astype(mx.float32))


def vision(model, tokenizer, image_path, out):
    rgb = prepare_image(image_path)
    pix = image_to_mlx(rgb, dtype=mx.bfloat16)
    if float(mx.sum(pix).item()) == 0:
        raise ValueError("控制实验仅覆盖归一化和非零的图像；零和分支另见运行时验收。")
    ids, mask, count = tokenize_multimodal_prompt(tokenizer)
    body = model.model
    sam = body.sam_model(pix)
    clip = body.vision_model(pix, sam)
    projected = body.projector(mx.concatenate(
        [clip[:, 1:], sam.reshape(sam.shape[0], -1, sam.shape[-1])], axis=-1))
    visual = model.encode_image(pix)
    mx.eval(sam, clip, projected, visual)
    assert count == visual.shape[0] == 1057
    embeds = body.build_inputs_embeds(mx.array([ids], dtype=mx.int32), np.asarray(mask),visual)
    first = model(inputs_embeds=embeds)[:, -1, :]
    save_arrays(out / "vision.npz", sam_model=array(sam),vision_model=array(clip),
             projector=array(projected), visual=array(visual),
             step0_via_official_forward=array(first)[0])
    bits = (array(pix).view(np.uint32) >> 16).astype("<u2")
    save_json(out / "vision.json", {
        "image":str(image_path), "input_sha256":hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "rgb_sha256":hashlib.sha256(rgb.tobytes()).hexdigest(),
        "normalized_bf16_nhwc_sha256":hashlib.sha256(bits.tobytes()).hexdigest(),
        "prompt_ids":ids, "visual_shape":list(visual.shape), "normalized_shape":list(bits.shape),
    })
    return visual, ids, mask


def decode(model, tokenizer, teacher_path, out, initial, limit, chunk, extra, greedy_limit):
    body = model.model
    teacher = tokenizer.encode(teacher_path.read_text(), add_special_tokens=False).ids[:limit]
    if len(teacher) != limit:
        raise ValueError("参考 SVG 没有足够的 token")
    targets = sorted(checkpoints(limit) | set(extra))
    if min(targets)<0 or max(targets)>limit:
        raise ValueError("检查位置超出测试范围")
    top = np.zeros((limit + 1, 2),dtype=np.int32)
    values = np.zeros((limit + 1, 2),dtype=np.float32)
    rows = {}
    cache = model.make_cache()
    for start, end in token_plan(limit, chunk):
        if start == -1:
            hidden = body.forward_decoder(inputs_embeds=initial,cache=cache)[:,-1:,:]
            first = 0
        else:
            hidden = body.forward_decoder(input_ids=mx.array([teacher[start:end]],dtype=mx.int32),
                                          cache=cache)
            first=start+1
        mx.eval(hidden, *[a.keys for a in cache], *[a.values for a in cache])
        assert all(a.offset == initial.shape[1] + end for a in cache)
        for offset in range(0, hidden.shape[1], 32):
            logits = array(model.lm_head(hidden[:,offset:offset+32,:]))[0].copy()
            idx = np.arange(len(logits))
            n = first + offset
            for p in targets:
                if n <= p < n+len(logits):
                    rows[str(p)] = logits[p-n].copy()
            a = logits.argmax(axis=1)
            v = logits[idx,a].copy()
            logits[idx,a] = -np.inf
            b = logits.argmax(axis=1)
            top[n:n+len(logits)] = np.stack((a,b),axis=1)
            values[n:n+len(logits)] = np.stack((v,logits[idx,b]),axis=1)
        if end==limit or end==32 or (end-32) % (chunk*8)==0:
            print("MLX teacher prefix", end, "of", limit, flush=True)
    del cache, hidden
    mx.clear_cache()
    full = mx.concatenate([initial,body.embed_tokens(mx.array([teacher],dtype=mx.int32))],axis=1)
    # 一次全序列无缓存前向检验全部相同的观测位置。
    h = body.forward_decoder(inputs_embeds=full)
    selected = mx.array([initial.shape[1]-1+p for p in targets],dtype=mx.int32)
    rows["uncached"] = array(model.lm_head(h[:,selected,:]))[0]
    free = []
    free_cache = model.make_cache()
    args = {"inputs_embeds":initial}
    for i in range(greedy_limit):
        last = body.forward_decoder(**args,cache=free_cache)[:,-1]
        scores = array(model.lm_head(last))[0].copy()
        winner = int(scores.argmax())
        winning_score = float(scores[winner])
        scores[winner] = -np.inf
        runner = int(scores.argmax())
        free.append([winner,runner,winning_score,float(scores[runner])])
        if winner == 1:
            break
        args = {"input_ids":mx.array([[winner]],dtype=mx.int32)}
    save_json(out / "greedy.json", {"limit":greedy_limit,"top2":free,
        "text":tokenizer.decode([r[0] for r in free],skip_special_tokens=False)})
    save_arrays(out / "decoder.npz", **rows, top2_ids=top, top2_values=values)
    save_json(out / "decoder.json", {
        "teacher_sha256":hashlib.sha256(teacher_path.read_bytes()).hexdigest(),
        "teacher_ids_sha256":hashlib.sha256(np.asarray(teacher,dtype="<i4").tobytes()).hexdigest(),
        "limit":limit, "chunk":chunk, "checkpoints":targets,
        "uncached_positions":targets, "uncached_full_length":int(full.shape[1]),
        "gpu_peak_memory_bytes":mx.get_peak_memory(),
    })


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,default=10032)
    parser.add_argument("--greedy-limit",type=int,default=128)
    parser.add_argument("--chunk",type=int,default=256)
    parser.add_argument("--image",type=Path,default=ROOT/"acceptance/inputs/03-city.jpg")
    parser.add_argument("--teacher",type=Path,default=ROOT/"acceptance/inputs/official-city.svg")
    parser.add_argument("--out",type=Path,default=ROOT/"parity/evidence/mlx")
    parser.add_argument("--cpu-vision",type=Path)
    parser.add_argument("--extra",type=int,nargs="*",default=[])
    args=parser.parse_args()
    validate_plan(args.limit,args.chunk,args.greedy_limit)
    binding=None
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/("decoder.json")).exists():
        raise FileExistsError("输出目录已有该阶段的证据。请使用新的 --out。")
    t=time.monotonic()
    model,tokenizer,_,_ = load_model(str(ROOT/"model"),quant="bf16")
    if args.cpu_vision:
        with np.load(args.cpu_vision) as doc:
            source=doc["visual"]
            binding={"source":str(args.cpu_vision.resolve()), "shape":list(source.shape),
                     "visual_sha256":visual_fingerprint(source),"method":"hashed_at_injection"}
            visual=mx.array(source).astype(mx.bfloat16)
        ids,mask,count=tokenize_multimodal_prompt(tokenizer)
        assert count==len(visual)
    else:
        visual,ids,mask=vision(model,tokenizer,args.image,args.out)
    initial=model.model.build_inputs_embeds(mx.array([ids],dtype=mx.int32),np.asarray(mask),visual)
    mx.eval(initial)
    mx.clear_cache()
    decode(model,tokenizer,args.teacher,args.out,initial,args.limit,args.chunk,args.extra,args.greedy_limit)
    if binding is not None:
        save_json(args.out/"injection-binding.json",binding)
    print("finished", round(time.monotonic()-t,2), flush=True)


if __name__=="__main__":
    main()
