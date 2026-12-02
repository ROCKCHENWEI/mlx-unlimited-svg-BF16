"""[INPUT] 验证后的权重、架构、分词器与图片。
[OUTPUT] 加载模型，生成原文、SVG 和统计。
[POS] 串联图像编码、提示预填充与解码。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from .checkpoint import DEFAULT_DIR, REVISION, RUNTIME_VERSION, verify_source
from .config import UnlimitedSVGConfig
from .language import DeepseekV2LanguageModel, KVCache, SwitchLinear
from .preprocess import (
    DEFAULT_PROMPT,
    extract_svg,
    image_to_mlx,
    load_tokenizer,
    prepare_image,
    tokenize_multimodal_prompt,
)
from .vision import CLIPVisionModel, MlpProjector, SAMViTEncoder


_CONV2D_WEIGHT_SUFFIXES = (
    "sam_model.patch_embed.proj.weight",
    "sam_model.neck.0.weight",
    "sam_model.neck.2.weight",
    "sam_model.net_2.weight",
    "sam_model.net_3.weight",
    "vision_model.embeddings.patch_embedding.weight",
)


class UnlimitedSVGInnerModel(nn.Module):
    """Matches the `model.*` hierarchy in `baidu/Unlimited-SVG` checkpoints."""

    def __init__(self, cfg: UnlimitedSVGConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.sam_model = SAMViTEncoder(cfg.sam)
        self.vision_model = CLIPVisionModel(cfg.clip)
        self.projector = MlpProjector(cfg.projector)
        self.image_newline = mx.zeros((cfg.language.hidden_size,), dtype=mx.bfloat16)
        self.view_seperator = mx.zeros((cfg.language.hidden_size,), dtype=mx.bfloat16)

        lang = DeepseekV2LanguageModel(cfg.language)
        self.embed_tokens = lang.embed_tokens
        self.layers = lang.layers
        self.norm = lang.norm

    def encode_image(self, pixel_values_nhwc: mx.array) -> mx.array:
        """Encode (1, H, W, 3) NHWC image into (N_vis, hidden_size) visual embeddings."""
        sam_feat = self.sam_model(pixel_values_nhwc)  # (B, 32, 32, 1024)
        clip_feat = self.vision_model(pixel_values_nhwc, sam_feat)  # (B, 1025, 1024)

        b, h, w, c = sam_feat.shape
        sam_flat = sam_feat.reshape(b, h * w, c)
        fused = mx.concatenate([clip_feat[:, 1:, :], sam_flat], axis=-1)  # (B, 1024, 2048)
        proj = self.projector(fused)  # (B, 1024, 1280)

        # Single-image global view layout: (32, 32, 1280) + newline -> (32, 33, 1280) -> + view_seperator
        n_dim = proj.shape[-1]
        proj_grid = proj[0].reshape(h, w, n_dim)
        newline_col = mx.broadcast_to(self.image_newline[None, None, :], (h, 1, n_dim))
        with_newlines = mx.concatenate([proj_grid, newline_col], axis=1).reshape(-1, n_dim)
        visual_tokens = mx.concatenate([with_newlines, self.view_seperator[None, :]], axis=0)
        return visual_tokens

    def build_inputs_embeds(
        self,
        input_ids: mx.array,
        images_seq_mask: np.ndarray,
        visual_tokens: mx.array,
    ) -> mx.array:
        """Replace `<image>` placeholder positions in token embeddings with visual_tokens."""
        embeds = self.embed_tokens(input_ids)  # (1, L, D)
        indices = np.flatnonzero(images_seq_mask)
        if len(indices) != visual_tokens.shape[0]:
            raise ValueError(
                f"Visual token count mismatch: mask has {len(indices)} slots, encoder produced {visual_tokens.shape[0]}"
            )
        # Contiguous fast path (always true for `<image> SVG:`)
        if len(indices) > 0 and indices[-1] - indices[0] + 1 == len(indices):
            start = int(indices[0])
            end = int(indices[-1]) + 1
            parts = []
            if start > 0:
                parts.append(embeds[:, :start, :])
            parts.append(visual_tokens[None, :, :].astype(embeds.dtype))
            if end < embeds.shape[1]:
                parts.append(embeds[:, end:, :])
            return mx.concatenate(parts, axis=1)

        out = embeds[0]
        out[mx.array(indices, dtype=mx.int32)] = visual_tokens.astype(embeds.dtype)
        return out[None, :, :]

    def forward_decoder(
        self,
        input_ids: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        cache: Optional[List[KVCache]] = None,
    ) -> mx.array:
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        mask = "causal" if h.shape[1] > 1 else None
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            h = layer(h, mask=mask, cache=layer_cache)
        return self.norm(h)


class UnlimitedSVGMLX(nn.Module):
    """Top-level pure MLX `UnlimitedSVGForCausalLM`."""

    def __init__(self, cfg: UnlimitedSVGConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = UnlimitedSVGInnerModel(cfg)
        self.lm_head = nn.Linear(cfg.language.hidden_size, cfg.language.vocab_size, bias=False)

    def make_cache(self) -> List[KVCache]:
        return [KVCache() for _ in self.model.layers]

    def encode_image(self, pixel_values_nhwc: mx.array) -> mx.array:
        return self.model.encode_image(pixel_values_nhwc)

    def __call__(
        self,
        input_ids: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        cache: Optional[List[KVCache]] = None,
    ) -> mx.array:
        hidden = self.model.forward_decoder(input_ids=input_ids, inputs_embeds=inputs_embeds, cache=cache)
        return self.lm_head(hidden)


@dataclass
class GenerationStats:
    prompt_tokens: int
    visual_tokens: int
    visual_placeholders: int
    vision_applied: bool
    generated_tokens: int
    vision_sec: float
    prefill_sec: float
    ttft_sec: float
    decode_sec: float
    total_sec: float
    prefill_tok_per_sec: float
    decode_tok_per_sec: float
    peak_mlx_bytes: int
    quantization: str
    stop_reason: str
    max_new_tokens: int
    effective_max_new_tokens: int
    context_limit: int
    weight_sha256: str
    model_revision: str
    runtime_version: str
    mlx_version: str


@dataclass
class GenerationResult:
    raw_text: str
    svg: Optional[str]
    xml_valid: bool
    stats: GenerationStats
    validation_error: str | None = None


def sanitize_weights(weights: Dict[str, mx.array], cfg: UnlimitedSVGConfig) -> Dict[str, mx.array]:
    """Convert HF PyTorch state_dict keys/layouts into MLX UnlimitedSVGMLX format."""
    is_mlx_native = any(".switch_mlp." in k or ".scales" in k for k in weights)
    if is_mlx_native:
        return weights

    sanitized: Dict[str, mx.array] = {}
    num_layers = cfg.language.num_hidden_layers
    num_experts = cfg.language.n_routed_experts
    expert_buckets: Dict[Tuple[int, str], List[Optional[mx.array]]] = {}

    for key, val in weights.items():
        # Detect MoE expert weight: model.layers.{L}.mlp.experts.{E}.{proj}.weight
        if ".mlp.experts." in key:
            parts = key.split(".")
            layer_idx = int(parts[2])
            expert_idx = int(parts[5])
            proj_name = parts[6]
            bucket_key = (layer_idx, proj_name)
            if bucket_key not in expert_buckets:
                expert_buckets[bucket_key] = [None] * num_experts
            expert_buckets[bucket_key][expert_idx] = val
            continue

        # Transpose PyTorch NCHW Conv2d weights (O, I, H, W) -> MLX NHWC (O, H, W, I)
        if any(key.endswith(suffix) for suffix in _CONV2D_WEIGHT_SUFFIXES) and val.ndim == 4:
            val = mx.transpose(val, (0, 2, 3, 1))

        sanitized[key] = val

    for (layer_idx, proj_name), items in expert_buckets.items():
        if any(item is None for item in items):
            missing = [idx for idx, item in enumerate(items) if item is None]
            raise ValueError(f"Missing experts {missing} for layer {layer_idx} {proj_name}")
        stacked = mx.stack(items, axis=0)
        sanitized[f"model.layers.{layer_idx}.mlp.switch_mlp.{proj_name}.weight"] = stacked

    return sanitized


def apply_quantization(
    model: UnlimitedSVGMLX,
    bits: int,
    group_size: int = 64,
    quantize_vision: bool = False,
    quantize_embeddings: bool = True,
    mixed_4bit: bool = False,
) -> UnlimitedSVGMLX:
    """Quantize supported linear/MoE/embedding modules cleanly to 4-bit, 8-bit, or 4-bit-mixed."""
    if bits not in (4, 8):
        raise ValueError(f"Unsupported quantization bits: {bits}. Expected 4 or 8.")

    def class_predicate(path: str, module: nn.Module) -> Union[bool, Dict[str, int]]:
        if not hasattr(module, "to_quantized"):
            return False
        if not quantize_vision and (
            path.startswith("model.sam_model")
            or path.startswith("model.vision_model")
            or path.startswith("model.projector")
        ):
            return False
        if not quantize_embeddings and not mixed_4bit and (path == "model.embed_tokens" or path == "lm_head"):
            return False
        if isinstance(module, (nn.Linear, SwitchLinear)):
            weight = getattr(module, "weight", None)
            if weight is not None and weight.shape[-1] % group_size != 0:
                return False
            if mixed_4bit:
                if "switch_mlp" in path:
                    return {"bits": 4, "group_size": group_size}
                return {"bits": 8, "group_size": group_size}
            return True
        if isinstance(module, nn.Embedding):
            if module.weight.shape[-1] % group_size != 0:
                return False
            if mixed_4bit:
                return {"bits": 8, "group_size": group_size}
            return True
        return False

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=class_predicate)
    return model


def resolve_model_dir(model_id_or_path: str | Path) -> Path:
    path = Path(model_id_or_path)
    if path.exists():
        return path
    raise FileNotFoundError(f"本地模型目录不存在: {path}")


def _load_safetensors_dir(model_dir: Path) -> Dict[str, mx.array]:
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    weights: Dict[str, mx.array] = {}
    for sf in files:
        # mx.load supports safetensors natively on Apple Silicon without PyTorch
        loaded = mx.load(str(sf))
        weights.update(loaded)
    return weights


def load_model(
    model_id_or_path: str | Path = DEFAULT_DIR,
    quant: str = "bf16",
    group_size: int = 64,
    quantize_vision: bool = False,
    quantize_embeddings: Optional[bool] = None,
) -> Tuple[UnlimitedSVGMLX, Tokenizer, UnlimitedSVGConfig, Path]:
    """Load Unlimited-SVG in pure MLX (`bf16`, `8-bit`, `4-bit`, or `4-bit-mixed`)."""
    model_dir = resolve_model_dir(model_id_or_path)
    cfg = UnlimitedSVGConfig.from_pretrained(model_dir)
    norm_quant = quant.lower().replace("-", "").replace("_", "")
    if cfg.quantization is not None and norm_quant == "bf16":
        raise ValueError("BF16 运行必须加载原始精度权重")
    source_sha = verify_source(model_dir) if norm_quant == "bf16" else ""
    tokenizer = load_tokenizer(model_dir)
    model = UnlimitedSVGMLX(cfg)

    raw_weights = _load_safetensors_dir(model_dir)
    weights = sanitize_weights(raw_weights, cfg)
    del raw_weights

    norm_quant = quant.lower().replace("-", "").replace("_", "")
    if cfg.quantization is not None:
        # Pre-quantized MLX checkpoint saved on disk
        q_bits = int(cfg.quantization["bits"])
        q_group = int(cfg.quantization.get("group_size", 64))
        q_vis = bool(cfg.quantization.get("quantize_vision", False))
        q_emb = bool(cfg.quantization.get("quantize_embeddings", q_bits == 8))
        q_mixed = bool(cfg.quantization.get("mixed_4bit", False))
        apply_quantization(
            model,
            bits=q_bits,
            group_size=q_group,
            quantize_vision=q_vis,
            quantize_embeddings=q_emb,
            mixed_4bit=q_mixed,
        )
        model.load_weights(list(weights.items()), strict=True)
    else:
        model.load_weights(list(weights.items()), strict=True)
        if norm_quant in ("8bit", "8"):
            q_emb = True if quantize_embeddings is None else quantize_embeddings
            apply_quantization(
                model,
                bits=8,
                group_size=group_size,
                quantize_vision=quantize_vision,
                quantize_embeddings=q_emb,
            )
        elif norm_quant in ("4bit", "4"):
            # Keep embed_tokens/lm_head in bf16 by default for 4-bit to preserve long-horizon XML accuracy.
            q_emb = False if quantize_embeddings is None else quantize_embeddings
            apply_quantization(
                model,
                bits=4,
                group_size=group_size,
                quantize_vision=quantize_vision,
                quantize_embeddings=q_emb,
            )
        elif norm_quant in ("4bitmixed", "mixed4bit"):
            apply_quantization(
                model,
                bits=4,
                group_size=group_size,
                quantize_vision=quantize_vision,
                quantize_embeddings=True,
                mixed_4bit=True,
            )
        elif norm_quant != "bf16":
            raise ValueError(f"Unknown quant option: {quant!r}. Use 'bf16', '8-bit', '4-bit', or '4-bit-mixed'.")

    model.actual_precision = (
        ("4-bit-mixed" if q_mixed else f"{q_bits}-bit") if cfg.quantization is not None
        else {"8bit": "8-bit", "8": "8-bit", "4bit": "4-bit", "4": "4-bit",
              "mixed4bit": "4-bit-mixed", "4bitmixed": "4-bit-mixed"}.get(norm_quant, norm_quant)
    )
    model.weight_sha256 = source_sha
    mx.eval(model.parameters())
    return model, tokenizer, cfg, model_dir


def quantize_and_save(
    model_id_or_path: str | Path,
    output_dir: str | Path,
    bits: int = 4,
    group_size: int = 64,
    quantize_vision: bool = False,
    quantize_embeddings: Optional[bool] = None,
    mixed_4bit: bool = False,
) -> Path:
    """Export a compact quantized MLX checkpoint (safetensors + config + tokenizer)."""
    quant_name = "4-bit-mixed" if mixed_4bit else f"{bits}-bit"
    q_emb = (True if mixed_4bit or bits == 8 else False) if quantize_embeddings is None else quantize_embeddings
    model, _, _, src_dir = load_model(
        model_id_or_path,
        quant=quant_name,
        group_size=group_size,
        quantize_vision=quantize_vision,
        quantize_embeddings=q_emb,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer & base config files
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "processor_config.json"):
        src_file = src_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, out / fname)

    with (src_dir / "config.json").open("r", encoding="utf-8") as f:
        cfg_json = json.load(f)
    cfg_json["quantization"] = {
        "bits": bits,
        "group_size": group_size,
        "mode": "affine",
        "quantize_vision": quantize_vision,
        "quantize_embeddings": q_emb,
        "mixed_4bit": mixed_4bit,
    }
    with (out / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg_json, f, indent=2)

    from mlx.utils import tree_flatten

    flat_weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / "model.safetensors"), flat_weights)
    return out


def _sample_next_token(
    logits: mx.array,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> mx.array:
    """Sample next token ID from (1, vocab) logits."""
    if temperature <= 0.0:
        return mx.argmax(logits, axis=-1)

    scaled = logits / temperature
    if 0.0 < top_p < 1.0:
        probs = mx.softmax(scaled, axis=-1)
        sorted_indices = mx.argsort(probs, axis=-1)
        sorted_probs = mx.take_along_axis(probs, sorted_indices, axis=-1)
        cum_probs = mx.cumsum(sorted_probs, axis=-1)
        # Mask out tokens whose cumulative mass strictly precedes (1 - top_p)
        keep = cum_probs > (1.0 - top_p)
        # Always keep the highest-probability token
        keep_top = mx.zeros_like(keep)
        keep_top[..., -1] = True
        keep = mx.logical_or(keep, keep_top)
        filtered = mx.where(keep, sorted_probs, 0.0)
        sampled_sorted_idx = mx.random.categorical(mx.log(mx.maximum(filtered, 1e-30)))
        return mx.take_along_axis(sorted_indices, sampled_sorted_idx[:, None], axis=-1).squeeze(-1)

    return mx.random.categorical(scaled)


def decode_budget(prompt_tokens: int, requested: int, context: int) -> tuple[int, str]:
    if not 1 <= requested <= 30000:
        raise ValueError("max_new_tokens 必须在 1 到 30000 之间")
    remaining = context - prompt_tokens
    if remaining <= 0:
        raise ValueError("输入已占满上下文")
    return (remaining, "context_limit") if remaining < requested else (requested, "max_new_tokens")


def generate_svg(
    model: UnlimitedSVGMLX,
    tokenizer: Tokenizer,
    image: Union[str, Path, Image.Image],
    prompt: str = DEFAULT_PROMPT,
    max_new_tokens: int = 30000,
    temperature: float = 0.0,
    top_p: float = 1.0,
    quant_label: str | None = None,
    on_token: Optional[Callable[[str], None]] = None,
    stop_on_svg_end: bool = False,
    cancel_requested: Optional[Callable[[], bool]] = None,
) -> GenerationResult:
    """End-to-end pure MLX image-to-SVG generation with exact timing and memory stats."""
    cfg = model.cfg
    if quant_label is not None and quant_label != model.actual_precision:
        raise ValueError(f"请求的精度 {quant_label} 与模型精度 {model.actual_precision} 不同")
    if not np.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("无效的采样参数")
    mx.reset_peak_memory()

    pil_padded = prepare_image(image, size=cfg.image_size)
    pixel_values = image_to_mlx(pil_padded, mean=cfg.image_mean, std=cfg.image_std, dtype=mx.bfloat16)

    prompt_ids, mask_list, n_vis = tokenize_multimodal_prompt(
        tokenizer,
        prompt=prompt,
        image_size=cfg.image_size,
        patch_size=cfg.patch_size,
        downsample_ratio=cfg.downsample_ratio,
        bos_token_id=cfg.language.bos_token_id,
        image_token_id=cfg.image_token_id,
    )
    if n_vis == 0:
        raise ValueError("图片提示词必须含一个 <image>")
    effective_limit, stop_reason = decode_budget(
        len(prompt_ids), max_new_tokens, cfg.language.max_position_embeddings
    )
    input_ids_arr = mx.array([prompt_ids], dtype=mx.int32)
    mask_np = np.asarray(mask_list, dtype=bool)

    t0 = time.perf_counter()
    # 百度用 BCHW 全图 BF16 求和决定是否替换图像占位。
    image_sum = mx.sum(pixel_values.transpose(0, 3, 1, 2).astype(mx.float32)).astype(mx.bfloat16)
    vision_applied = image_sum.item() != 0
    if vision_applied:
        visual_tokens = model.encode_image(pixel_values)
        mx.eval(visual_tokens)
        inputs_embeds = model.model.build_inputs_embeds(input_ids_arr, mask_np, visual_tokens)
    else:
        inputs_embeds = model.model.embed_tokens(input_ids_arr)
    t_vision = time.perf_counter()
    mx.clear_cache()
    cache = model.make_cache()

    t_prefill_start = time.perf_counter()
    logits = model(inputs_embeds=inputs_embeds, cache=cache)
    last_logits = logits[:, -1, :]
    next_tok = _sample_next_token(last_logits, temperature=temperature, top_p=top_p)
    mx.eval(next_tok, *[c.keys for c in cache], *[c.values for c in cache])
    t_first_tok = time.perf_counter()

    eos_ids = {cfg.language.eos_token_id}
    generated_ids: List[int] = []
    stream = DecodeStream(skip_special_tokens=False) if on_token is not None else None
    emitted = 0

    def _decode_step(tok: mx.array) -> mx.array:
        step_logits = model(input_ids=tok[:, None], cache=cache)[:, -1, :]
        return _sample_next_token(step_logits, temperature=temperature, top_p=top_p)

    t_decode_start = time.perf_counter()
    cur_tok = next_tok
    try:
        for step in range(effective_limit):
            if cancel_requested is not None and cancel_requested():
                stop_reason = "cancelled"
                break
            nxt_tok = None
            if step + 1 < effective_limit:
                nxt_tok = _decode_step(cur_tok)
                mx.async_eval(nxt_tok)
            tok_id = int(cur_tok.item())
            if tok_id in eos_ids:
                stop_reason = "eos"
                break
            generated_ids.append(tok_id)
            if stream is not None and on_token is not None:
                chunk = stream.step(tokenizer, tok_id)
                if chunk:
                    on_token(chunk)
                    emitted += len(chunk)
            if stop_on_svg_end:
                tail = tokenizer.decode(generated_ids[-8:], skip_special_tokens=False)
                if "</svg>" in tail or "/>" in tail:
                    try:
                        extract_svg(tokenizer.decode(generated_ids, skip_special_tokens=False))
                    except (ValueError, SyntaxError):
                        pass
                    else:
                        stop_reason = "svg_end"
                        break
            cur_tok = nxt_tok
    except KeyboardInterrupt:
        stop_reason = "cancelled"

    t_end = time.perf_counter()
    mx.synchronize()

    vision_sec = t_vision - t0
    prefill_sec = t_first_tok - t_prefill_start
    ttft_sec = t_first_tok - t0
    decode_tokens = max(0, len(generated_ids) - 1)
    decode_sec = max(1e-9, t_end - t_decode_start)
    total_sec = t_end - t0

    raw_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
    if on_token is not None and emitted < len(raw_text):
        on_token(raw_text[emitted:])
    svg_str: Optional[str] = None
    xml_valid = False
    validation_error = None
    try:
        svg_str = extract_svg(raw_text, validate_xml=True)
        xml_valid = True
    except (ValueError, SyntaxError) as exc:
        validation_error = str(exc)
    if stop_reason not in ("eos", "svg_end"):
        validation_error = validation_error or "解码提前停止"
        svg_str = None
        xml_valid = False

    stats = GenerationStats(
        prompt_tokens=len(prompt_ids),
        visual_tokens=n_vis if vision_applied else 0,
        visual_placeholders=n_vis,
        vision_applied=vision_applied,
        generated_tokens=len(generated_ids),
        vision_sec=vision_sec,
        prefill_sec=prefill_sec,
        ttft_sec=ttft_sec,
        decode_sec=decode_sec,
        total_sec=total_sec,
        prefill_tok_per_sec=len(prompt_ids) / max(prefill_sec, 1e-9),
        decode_tok_per_sec=decode_tokens / decode_sec if decode_tokens > 0 else 0.0,
        peak_mlx_bytes=int(mx.get_peak_memory()),
        quantization=model.actual_precision,
        stop_reason=stop_reason,
        max_new_tokens=max_new_tokens,
        effective_max_new_tokens=effective_limit,
        context_limit=cfg.language.max_position_embeddings,
        weight_sha256=model.weight_sha256,
        model_revision=REVISION if model.weight_sha256 else "",
        runtime_version=RUNTIME_VERSION,
        mlx_version=mx.__version__,
    )
    return GenerationResult(raw_text=raw_text, svg=svg_str, xml_valid=xml_valid, stats=stats,
                            validation_error=validation_error)
