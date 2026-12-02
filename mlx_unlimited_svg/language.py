"""[INPUT] 语言配置与 MLX 的矩阵运算。
[OUTPUT] 提供缓存、注意力、路由和语言层。
[POS] 接收含视觉嵌入的提示并生成隐藏状态。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import LanguageConfig


class KVCache:
    """Pre-allocated growing KV cache per layer for O(1) amortized append during long SVG decoding."""

    def __init__(self, step: int = 256) -> None:
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset: int = 0
        self.step: int = step

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> Tuple[mx.array, mx.array]:
        prev = self.offset
        num_new = keys.shape[2]
        if self.keys is None or (prev + num_new) > self.keys.shape[2]:
            b, n_kv_heads, _, head_dim = keys.shape
            n_steps = (self.step + num_new - 1) // self.step
            alloc = n_steps * self.step
            new_k = mx.zeros((b, n_kv_heads, alloc, head_dim), dtype=keys.dtype)
            new_v = mx.zeros((b, n_kv_heads, alloc, head_dim), dtype=values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys = new_k
                self.values = new_v

        self.offset += num_new
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]


class DeepseekV2Attention(nn.Module):
    """Standard Llama-style MHA/GQA attention used when `use_mla=False`."""

    def __init__(self, cfg: LanguageConfig) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=cfg.attention_bias)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=cfg.rope_theta)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[str] = None,
        cache: Optional[KVCache] = None,
    ) -> mx.array:
        b, l, _ = x.shape
        q = self.q_proj(x).reshape(b, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, l, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, l, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        sdpa_mask = "causal" if (mask == "causal" and l > 1) else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=sdpa_mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, l, self.num_heads * self.head_dim)
        return self.o_proj(out)


class DeepseekV2MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class SwitchLinear(nn.Module):
    """Stacked expert linear layer executed via `mx.gather_mm`."""

    def __init__(self, input_dims: int, output_dims: int, num_experts: int) -> None:
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.num_experts = num_experts
        self.weight = mx.zeros((num_experts, output_dims, input_dims), dtype=mx.bfloat16)

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        lhs_indices: Optional[mx.array] = None,
        sorted_indices: bool = False,
    ) -> mx.array:
        return mx.gather_mm(
            x,
            self.weight.swapaxes(-1, -2),
            lhs_indices=lhs_indices,
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )

    def to_quantized(self, group_size: int = 64, bits: int = 4, mode: str = "affine") -> "QuantizedSwitchLinear":
        return QuantizedSwitchLinear(self, group_size=group_size, bits=bits, mode=mode)


class QuantizedSwitchLinear(nn.Module):
    """Quantized stacked expert linear layer executed via `mx.gather_qmm`."""

    def __init__(
        self,
        other: Optional[SwitchLinear] = None,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        num_experts: int = 64,
        input_dims: int = 1280,
        output_dims: int = 896,
    ) -> None:
        super().__init__()
        self.group_size = group_size
        self.bits = bits
        self.mode = mode
        if other is not None:
            self.num_experts = other.num_experts
            self.input_dims = other.input_dims
            self.output_dims = other.output_dims
            w, scales, biases = mx.quantize(other.weight, group_size=group_size, bits=bits, mode=mode)
            self.weight = w
            self.scales = scales
            self.biases = biases
        else:
            self.num_experts = num_experts
            self.input_dims = input_dims
            self.output_dims = output_dims
            pack_factor = 32 // bits
            self.weight = mx.zeros((num_experts, output_dims, input_dims // pack_factor), dtype=mx.uint32)
            self.scales = mx.zeros((num_experts, output_dims, input_dims // group_size), dtype=mx.bfloat16)
            self.biases = mx.zeros((num_experts, output_dims, input_dims // group_size), dtype=mx.bfloat16)

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        lhs_indices: Optional[mx.array] = None,
        sorted_indices: bool = False,
    ) -> mx.array:
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            self.biases,
            lhs_indices=lhs_indices,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=sorted_indices,
        )


class SwitchGLU(nn.Module):
    """Fused SwiGLU across `num_experts` routed experts using `SwitchLinear`/`QuantizedSwitchLinear`."""

    def __init__(self, input_dims: int, hidden_dims: int, num_experts: int) -> None:
        super().__init__()
        self.gate_proj = SwitchLinear(input_dims, hidden_dims, num_experts)
        self.up_proj = SwitchLinear(input_dims, hidden_dims, num_experts)
        self.down_proj = SwitchLinear(hidden_dims, input_dims, num_experts)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # x: (N, D), indices: (N, K)
        if x.shape[0] >= 64:
            # Sort expert indices during prefill for coalesced reads without duplicating x.
            n, k = indices.shape
            flat_idx = indices.reshape(-1)
            order = mx.argsort(flat_idx)
            inv_order = mx.argsort(order)
            idx_sorted = flat_idx[order]
            lhs_sorted = order // k
            x_in = x[:, None, :]  # (N, 1, D)
            g = self.gate_proj(x_in, idx_sorted, lhs_indices=lhs_sorted, sorted_indices=True)
            u = self.up_proj(x_in, idx_sorted, lhs_indices=lhs_sorted, sorted_indices=True)
            d = self.down_proj(nn.silu(g) * u, idx_sorted, sorted_indices=True)
            return d[inv_order].reshape(n, k, -1)

        x_in = mx.expand_dims(x, (-2, -3))  # (N, 1, 1, D)
        g = self.gate_proj(x_in, indices, sorted_indices=False)
        u = self.up_proj(x_in, indices, sorted_indices=False)
        out = self.down_proj(nn.silu(g) * u, indices, sorted_indices=False)
        return out.squeeze(-2)


class MoEGate(nn.Module):
    def __init__(self, cfg: LanguageConfig) -> None:
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.n_routed_experts = cfg.n_routed_experts
        self.routed_scaling_factor = cfg.routed_scaling_factor
        self.norm_topk_prob = cfg.norm_topk_prob
        self.scoring_func = cfg.scoring_func
        self.weight = mx.zeros((cfg.n_routed_experts, cfg.hidden_size), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        # Upstream computes gate logits and softmax in float32.
        logits = mx.matmul(x.astype(mx.float32), self.weight.T.astype(mx.float32))
        if self.scoring_func == "softmax":
            scores = mx.softmax(logits, axis=-1)
        elif self.scoring_func == "sigmoid":
            scores = mx.sigmoid(logits)
        else:
            raise ValueError(f"Unsupported scoring_func: {self.scoring_func}")

        topk_idx = mx.argpartition(-scores, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        topk_weight = mx.take_along_axis(scores, topk_idx, axis=-1)

        if self.top_k > 1 and self.norm_topk_prob:
            denom = mx.sum(topk_weight, axis=-1, keepdims=True) + 1e-20
            topk_weight = topk_weight / denom * self.routed_scaling_factor
        elif self.routed_scaling_factor != 1.0:
            topk_weight = topk_weight * self.routed_scaling_factor

        return topk_idx, topk_weight


class DeepseekV2MoE(nn.Module):
    def __init__(self, cfg: LanguageConfig) -> None:
        super().__init__()
        self.gate = MoEGate(cfg)
        self.switch_mlp = SwitchGLU(
            input_dims=cfg.hidden_size,
            hidden_dims=cfg.moe_intermediate_size,
            num_experts=cfg.n_routed_experts,
        )
        self.shared_experts = (
            DeepseekV2MLP(cfg.hidden_size, cfg.moe_intermediate_size * cfg.n_shared_experts)
            if cfg.n_shared_experts
            else None
        )

    def __call__(self, x: mx.array) -> mx.array:
        b, l, d = x.shape
        x_flat = x.reshape(b * l, d)
        topk_idx, topk_weight = self.gate(x_flat)
        expert_outs = self.switch_mlp(x_flat, topk_idx)  # (N, K, D)
        y = mx.sum(expert_outs.astype(mx.float32) * topk_weight[..., None], axis=1).astype(x.dtype)
        y = y.reshape(b, l, d)
        if self.shared_experts is not None:
            y = y + self.shared_experts(x)
        return y


class DeepseekV2DecoderLayer(nn.Module):
    def __init__(self, cfg: LanguageConfig, layer_idx: int) -> None:
        super().__init__()
        if cfg.use_mla:
            raise NotImplementedError("Only use_mla=False (MHA/GQA) is configured for Unlimited-SVG.")
        self.self_attn = DeepseekV2Attention(cfg)
        is_moe = (
            cfg.n_routed_experts is not None
            and layer_idx >= cfg.first_k_dense_replace
            and layer_idx % cfg.moe_layer_freq == 0
        )
        self.mlp = DeepseekV2MoE(cfg) if is_moe else DeepseekV2MLP(cfg.hidden_size, cfg.intermediate_size)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[str] = "causal",
        cache: Optional[KVCache] = None,
    ) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class DeepseekV2LanguageModel(nn.Module):
    def __init__(self, cfg: LanguageConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = [DeepseekV2DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)]
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def make_cache(self) -> List[KVCache]:
        return [KVCache() for _ in self.layers]

    def __call__(
        self,
        input_ids: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        cache: Optional[List[KVCache]] = None,
    ) -> mx.array:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            h = self.embed_tokens(input_ids)
        else:
            h = inputs_embeds

        mask = "causal" if h.shape[1] > 1 else None
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            h = layer(h, mask=mask, cache=layer_cache)

        return self.norm(h)
