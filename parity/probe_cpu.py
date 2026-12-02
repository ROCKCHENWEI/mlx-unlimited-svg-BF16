"""[INPUT] 百度本地 BF16 权重、原图、固定 SVG 教师文本。
[OUTPUT] CPU 张量、采样位置的全词表 logits 和逐位置前二候选。
[POS] parity 的 PyTorch eager CPU 对照。直接调用官方模块。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

from PIL import Image, ImageOps
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer, DynamicCache

from protocol import checkpoints, save_arrays, save_json, token_plan, validate_plan

ROOT = Path(__file__).resolve().parent.parent


def load_reference(directory):
    files = list(directory.glob("model*.safetensors"))
    assert len(files) == 1, files
    with safe_open(files[0], framework="pt", device="cpu") as shard:
        opts = {"low_cpu_mem_usage": True}
        if shard.metadata() is None:
            opts = {"low_cpu_mem_usage": False, "state_dict": load_file(files[0])}
    model = AutoModel.from_pretrained(str(directory), local_files_only=True,
        trust_remote_code=True, use_safetensors=True, torch_dtype=torch.bfloat16,
        attn_implementation="eager", **opts).eval()
    positions = model.model.vision_model.embeddings.position_ids
    assert torch.equal(positions[0], torch.arange(positions.shape[1]))
    return model


def prepare(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        return ImageOps.pad(image.convert("RGB"), (2048, 2048),
            method=Image.Resampling.BICUBIC, color=(127, 127, 127))


def trace_vision(model, tokenizer, image_path, out):
    # 通过官方类的真实 forward 钩取中间阶段。仅覆盖 CUDA mask 的设备选择。
    import importlib
    from unittest.mock import patch
    module = importlib.import_module(type(model).__module__)
    transform = module.BasicImageTransform()
    rgb = prepare(image_path)
    pixels = transform(rgb).unsqueeze(0).to(torch.bfloat16)
    body = model.model
    layers = {}
    hooks = []
    for name in ["sam_model", "vision_model", "projector"]:
        def capture(module_, args, result, key=name):
            value = result.permute(0, 2, 3, 1) if key == "sam_model" else result
            layers[key] = value.float().numpy()
            print("captured", key, tuple(value.shape), flush=True)
        hooks.append(getattr(body, name).register_forward_hook(capture))
    suffix = tokenizer.encode(" SVG:", add_special_tokens=False)
    ids = torch.tensor([[0] + [128815] * 1057 + suffix], dtype=torch.long)
    mask = ids == 128815
    hidden = {}
    def capture_input(module_, args, kwargs):
        hidden["embeds"] = args[0] if args else kwargs["hidden_states"]
    hooks.append(body.layers[0].register_forward_pre_hook(capture_input, with_kwargs=True))
    try:
        # 单一 CPU 进程；直接前向内唯一 .cuda() 为图像 mask。
        with patch.object(torch.Tensor, "cuda", lambda tensor, *a, **kw: tensor.cpu()):
            output = body(input_ids=ids, images=[(torch.zeros_like(pixels), pixels)],
                          images_seq_mask=mask, images_spatial_crop=torch.tensor([[1, 1]]),
                          use_cache=False)
    finally:
        for handle in hooks:
            handle.remove()
    visual = hidden["embeds"][0, mask[0]].float().numpy()
    layers["visual"] = visual
    layers["step0_via_official_forward"] = model.lm_head(output[0][:, -1]).float().numpy()[0]
    save_arrays(out / "vision.npz", **layers)
    normalized = pixels.permute(0, 2, 3, 1).contiguous().view(torch.uint16).numpy()
    save_json(out / "vision.json", {
        "image": str(image_path), "input_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "normalized_bf16_nhwc_sha256": hashlib.sha256(normalized.tobytes()).hexdigest(),
        "normalized_shape": list(normalized.shape), "prompt_ids": ids[0].tolist(),
        "visual_shape": list(visual.shape), "sum_bf16": pixels.sum().item(),
        "torch": torch.__version__, "threads": torch.get_num_threads(),
    })


def decode(model, tokenizer, teacher_path, out, limit, chunk, greedy_limit):
    teacher = tokenizer.encode(teacher_path.read_text(), add_special_tokens=False)[:limit]
    if len(teacher) != limit:
        raise ValueError("参考 SVG 没有足够的 token")
    metadata = json.loads((out / "vision.json").read_text())
    with np.load(out / "vision.npz") as evidence:
        visual = torch.tensor(evidence["visual"], dtype=torch.bfloat16)
    ids = torch.tensor([metadata["prompt_ids"]])
    mask = ids[0] == 128815
    body = model.model
    initial = body.embed_tokens(ids)
    initial[0, mask] = visual
    # 仅绕过重复的视觉编码；语言层、位置、掩码、路由和缓存均来自官方实现。
    forward = super(type(body), body).forward
    cache = DynamicCache()
    targets = checkpoints(limit)
    top = np.zeros((limit + 1, 2), dtype=np.int32)
    values = np.zeros((limit + 1, 2), dtype=np.float32)
    rows = {}
    totals = {}
    import_key = hashlib.sha256(np.asarray(teacher,dtype="<i4").tobytes()).hexdigest()
    checkpoint = out / "decoder-resume.pt"
    resume_after = -1
    signature = (metadata["normalized_bf16_nhwc_sha256"], import_key, limit, chunk, greedy_limit, torch.__version__.__str__())
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if tuple(saved["signature"]) != signature:
            raise ValueError("已存进度的图片、教师前缀或推理参数不同")
        cache = DynamicCache.from_legacy_cache(saved["kv"])
        resume_after = saved["prefix"]
        assert cache.get_seq_length() == len(metadata["prompt_ids"]) + resume_after
        top[:] = saved["top"].numpy()
        values[:] = saved["values"].numpy()
        rows = {k:v.numpy() for k,v in saved["rows"].items()}
        del saved
        print("resuming CPU prefix", resume_after, flush=True)
    for start, end in token_plan(limit, chunk):
        if end <= resume_after:
            continue
        if start == -1:
            result = forward(inputs_embeds=initial, past_key_values=cache, use_cache=True)
            hidden = result[0][:, -1:, :]
            first = 0
        else:
            result = forward(input_ids=torch.tensor([teacher[start:end]]),
                             past_key_values=cache, use_cache=True)
            hidden = result[0]
            first = start + 1
        assert cache.get_seq_length() == len(metadata["prompt_ids"]) + end
        for offset in range(0, hidden.shape[1], 32):
            logits = model.lm_head(hidden[:, offset:offset+32, :]).float()[0]
            n = first + offset
            # argmax 对并列值取首个，符合 HF greedy；第二个也以首个索引优先。
            first_ids = logits.argmax(-1)
            first_vals = logits.gather(1, first_ids[:,None]).squeeze(1)
            for i in range(len(logits)):
                if n+i in targets:
                    rows[str(n+i)] = logits[i].numpy().copy()
            logits.scatter_(1, first_ids[:,None], -float("inf"))
            second_ids = logits.argmax(-1)
            second_vals = logits.gather(1, second_ids[:,None]).squeeze(1)
            top[n:n+len(logits)] = torch.stack((first_ids, second_ids),dim=1).numpy()
            values[n:n+len(logits)] = torch.stack((first_vals, second_vals),dim=1).numpy()
        if end == 32 or end == limit or (end-32) % (chunk*4) == 0:
            # 完整结果提交前保留一份原子 KV 快照，防止任务中断丢失长前缀。
            if limit > 1000:
                temp = checkpoint.with_suffix(".pending")
                torch.save({"kv":cache.to_legacy_cache(), "prefix":end,
                    "signature":signature, "top":torch.from_numpy(top), "values":torch.from_numpy(values),
                    "rows":{k:torch.from_numpy(v) for k,v in rows.items()}}, temp)
                temp.replace(checkpoint)
            print("CPU teacher prefix", end, "of", limit, flush=True)
    # CPU 无缓存完整短前缀对照。
    joined = torch.cat([initial, body.embed_tokens(torch.tensor([teacher[:32]]))],dim=1)
    unbiased = forward(inputs_embeds=joined, use_cache=False)[0][:,-1]
    totals["uncached32"] = model.lm_head(unbiased).float().numpy()[0]
    free = []
    free_cache = DynamicCache()
    args = {"inputs_embeds":initial}
    for i in range(greedy_limit):
        last = forward(**args, past_key_values=free_cache, use_cache=True)[0][:,-1]
        scores = model.lm_head(last).float()[0]
        winner = int(scores.argmax())
        winning_score = float(scores[winner])
        scores[winner] = -float("inf")
        runner = int(scores.argmax())
        free.append([winner,runner,winning_score,float(scores[runner])])
        if winner == tokenizer.eos_token_id:
            break
        args = {"input_ids":torch.tensor([[winner]], dtype=torch.long)}
    save_json(out / "greedy.json", {"limit":greedy_limit, "top2":free,
        "text":tokenizer.decode([r[0] for r in free])})
    save_arrays(out / "decoder.npz", **rows, **totals, top2_ids=top, top2_values=values)
    save_json(out / "decoder.json", {"teacher_sha256": hashlib.sha256(teacher_path.read_bytes()).hexdigest(),
        "teacher_ids_sha256": hashlib.sha256(np.asarray(teacher,dtype="<i4").tobytes()).hexdigest(),
        "limit": limit, "chunk": chunk, "checkpoints": sorted(targets),
        "generation_positions": "count of forced SVG tokens after complete prompt",
        "prefix_source":str(teacher_path), "cpu_full_uncached_check":32})
    checkpoint.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["vision","decoder"])
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--limit",type=int,default=10032)
    parser.add_argument("--greedy-limit",type=int,default=128)
    parser.add_argument("--chunk",type=int,default=256)
    parser.add_argument("--image",type=Path,default=ROOT/"acceptance/inputs/03-city.jpg")
    parser.add_argument("--teacher",type=Path,default=ROOT/"acceptance/inputs/official-city.svg")
    parser.add_argument("--out",type=Path,default=ROOT/"parity/evidence/cpu")
    args=parser.parse_args()
    validate_plan(args.limit,args.chunk,args.greedy_limit)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/(args.stage+".json")).exists():
        raise FileExistsError("输出目录已有该阶段的证据。请使用新的 --out。")
    torch.set_num_threads(args.threads)
    t = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT/"model"), trust_remote_code=True, local_files_only=True)
    model = load_reference(ROOT / "model")
    print("model loaded", round(time.monotonic()-t,2), flush=True)
    with torch.inference_mode():
        if args.stage=="vision":
            trace_vision(model,tokenizer,args.image,args.out)
        else:
            decode(model,tokenizer,args.teacher,args.out,args.limit,args.chunk,args.greedy_limit)
    print("finished", args.stage, round(time.monotonic()-t,2), flush=True)


if __name__=="__main__":
    main()
