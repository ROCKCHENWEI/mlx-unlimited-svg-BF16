"""[INPUT] 视觉配置与归一化的 NHWC 图像。
[OUTPUT] 提供 SAM、CLIP 以及投影层。
[POS] 为解码器提供全图视觉特征。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import CLIPConfig, ProjectorConfig, SAMConfig


def _cubic_weights(x: np.ndarray, a: float = -0.5) -> np.ndarray:
    """Keys cubic convolution kernel. PyTorch antialias bicubic uses a=-0.5."""
    ax = np.abs(x)
    ax2 = ax * ax
    ax3 = ax2 * ax
    w = np.zeros_like(ax, dtype=np.float64)
    m1 = ax <= 1.0
    m2 = (ax > 1.0) & (ax < 2.0)
    w[m1] = (a + 2.0) * ax3[m1] - (a + 3.0) * ax2[m1] + 1.0
    w[m2] = a * ax3[m2] - 5.0 * a * ax2[m2] + 8.0 * a * ax[m2] - 4.0 * a
    return w


def _bicubic_1d_weights(in_size: int, out_size: int, antialias: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 1D resampling indices and normalized weights matching PyTorch align_corners=False."""
    scale = in_size / float(out_size)
    if antialias and scale > 1.0:
        invscale = 1.0 / scale
        support = 2.0 * scale
        a = -0.5
    else:
        invscale = 1.0
        support = 2.0
        a = -0.5 if antialias else -0.75

    centers = (np.arange(out_size, dtype=np.float64) + 0.5) * scale - 0.5
    k_max = int(math.ceil(support)) + 1
    offsets = np.arange(-k_max, k_max + 1, dtype=np.int64)
    xmin = np.floor(centers).astype(np.int64)
    grid = xmin[:, None] + offsets[None, :]
    dists = (centers[:, None] - grid.astype(np.float64)) * invscale
    weights = _cubic_weights(dists, a=a)
    valid = np.abs(dists) < 2.0
    if antialias:
        valid = valid & (grid >= 0) & (grid < in_size)
    weights = np.where(valid, weights, 0.0)
    weight_sums = weights.sum(axis=1, keepdims=True)
    weight_sums = np.where(weight_sums != 0.0, weight_sums, 1.0)
    weights = weights / weight_sums
    clamped_grid = np.clip(grid, 0, in_size - 1)
    return clamped_grid, weights.astype(np.float32)


def bicubic_resize_nhwc(x: mx.array, out_h: int, out_w: int, antialias: bool = True) -> mx.array:
    """Separable bicubic resize for (B, H, W, C) arrays matching PyTorch align_corners=False."""
    b, in_h, in_w, c = x.shape
    if in_h == out_h and in_w == out_w:
        return x

    orig_dtype = x.dtype
    arr = np.asarray(x.astype(mx.float32))

    # Resize H
    idx_h, w_h = _bicubic_1d_weights(in_h, out_h, antialias=antialias)
    # arr[:, idx_h, :, :] -> (B, out_h, K, in_w, C)
    gathered_h = arr[:, idx_h, :, :]
    arr_h = np.einsum("bhkwc,hk->bhwc", gathered_h, w_h)

    # Resize W
    idx_w, w_w = _bicubic_1d_weights(in_w, out_w, antialias=antialias)
    gathered_w = arr_h[:, :, idx_w, :]
    arr_hw = np.einsum("bhwkc,wk->bhwc", gathered_w, w_w)

    return mx.array(arr_hw, dtype=mx.float32).astype(orig_dtype)


def linear_interpolate_1d(x: mx.array, target_len: int) -> mx.array:
    """1D linear interpolation along axis 0 for (L, C) matching F.interpolate(..., mode='linear')."""
    src_len = x.shape[0]
    if src_len == target_len:
        return x
    orig_dtype = x.dtype
    x_f32 = x.astype(mx.float32)
    scale = src_len / float(target_len)
    pos = (mx.arange(target_len, dtype=mx.float32) + 0.5) * scale - 0.5
    pos = mx.clip(pos, 0.0, float(src_len - 1))
    idx0 = mx.floor(pos).astype(mx.int32)
    idx1 = mx.minimum(idx0 + 1, src_len - 1)
    w = (pos - idx0.astype(mx.float32))[:, None]
    out = x_f32[idx0] * (1.0 - w) + x_f32[idx1] * w
    return out.astype(orig_dtype)


def quick_gelu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(1.702 * x)


# ==============================================================================
# SAM ViT-B Vision Tower (NHWC)
# ==============================================================================


class LayerNorm2d(nn.Module):
    """Channel-last LayerNorm over NHWC feature maps (equivalent to PyTorch LayerNorm2d on NCHW)."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = mx.ones((num_channels,))
        self.bias = mx.zeros((num_channels,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.layer_norm(x, self.weight, self.bias, self.eps)


class PatchEmbed(nn.Module):
    def __init__(self, kernel_size: int = 16, stride: int = 16, in_chans: int = 3, embed_dim: int = 768) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            bias=True,
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.proj(x)


class SAMMLPBlock(nn.Module):
    def __init__(self, embedding_dim: int, mlp_dim: int) -> None:
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim, bias=True)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.lin2(nn.gelu(self.lin1(x)))


def window_partition(x: mx.array, window_size: int) -> Tuple[mx.array, Tuple[int, int]]:
    b, h, w, c = x.shape
    pad_h = (window_size - h % window_size) % window_size
    pad_w = (window_size - w % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = mx.pad(x, [(0, 0), (0, pad_h), (0, pad_w), (0, 0)])
    hp, wp = h + pad_h, w + pad_w
    x = x.reshape(b, hp // window_size, window_size, wp // window_size, window_size, c)
    windows = x.transpose(0, 1, 3, 2, 4, 5).reshape(-1, window_size, window_size, c)
    return windows, (hp, wp)


def window_unpartition(
    windows: mx.array, window_size: int, pad_hw: Tuple[int, int], hw: Tuple[int, int]
) -> mx.array:
    hp, wp = pad_hw
    h, w = hw
    b = windows.shape[0] // (hp * wp // window_size // window_size)
    x = windows.reshape(b, hp // window_size, wp // window_size, window_size, window_size, -1)
    x = x.transpose(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, -1)
    if hp > h or wp > w:
        x = x[:, :h, :w, :]
    return x


def get_rel_pos(q_size: int, k_size: int, rel_pos: mx.array) -> mx.array:
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel_dist:
        rel_pos_resized = linear_interpolate_1d(rel_pos, max_rel_dist)
    else:
        rel_pos_resized = rel_pos

    q_coords = mx.arange(q_size, dtype=mx.float32)[:, None] * max(k_size / q_size, 1.0)
    k_coords = mx.arange(k_size, dtype=mx.float32)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos_resized[relative_coords.astype(mx.int32)]


def add_decomposed_rel_pos(
    q: mx.array,
    rel_pos_h: mx.array,
    rel_pos_w: mx.array,
    q_size: Tuple[int, int],
    k_size: Tuple[int, int],
) -> Tuple[mx.array, mx.array]:
    """Compute decomposed relative position bias terms (B_heads, q_h*q_w, k_h, 1) and (B_heads, q_h*q_w, 1, k_w)."""
    q_h, q_w = q_size
    k_h, k_w = k_size
    rh = get_rel_pos(q_h, k_h, rel_pos_h)  # (q_h, k_h, D)
    rw = get_rel_pos(q_w, k_w, rel_pos_w)  # (q_w, k_w, D)

    bh, _, dim = q.shape
    r_q = q.reshape(bh, q_h, q_w, dim)

    # rel_h: for each h in [0, q_h): (BH, W, D) @ (D, k_h) -> (BH, W, k_h)
    rel_h = mx.matmul(
        r_q.transpose(1, 0, 2, 3),  # (q_h, BH, q_w, D)
        rh.swapaxes(-1, -2)[:, None, :, :],  # (q_h, 1, D, k_h)
    ).transpose(1, 0, 2, 3)  # (BH, q_h, q_w, k_h)

    # rel_w: for each w in [0, q_w): (BH, H, D) @ (D, k_w) -> (BH, H, k_w)
    rel_w = mx.matmul(
        r_q.transpose(2, 0, 1, 3),  # (q_w, BH, q_h, D)
        rw.swapaxes(-1, -2)[:, None, :, :],  # (q_w, 1, D, k_w)
    ).transpose(1, 2, 0, 3)  # (BH, q_h, q_w, k_w)

    rel_h = rel_h.reshape(bh, q_h * q_w, k_h, 1)
    rel_w = rel_w.reshape(bh, q_h * q_w, 1, k_w)
    return rel_h, rel_w


class SAMAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        qkv_bias: bool = True,
        use_rel_pos: bool = True,
        input_size: Tuple[int, int] = (64, 64),
        global_attn_chunk_size: int = 1024,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.global_attn_chunk_size = global_attn_chunk_size

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=True)

        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            self.rel_pos_h = mx.zeros((2 * input_size[0] - 1, self.head_dim))
            self.rel_pos_w = mx.zeros((2 * input_size[1] - 1, self.head_dim))

    def __call__(self, x: mx.array) -> mx.array:
        b, h, w, _ = x.shape
        n = h * w
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).transpose(2, 0, 3, 1, 4)
        q = qkv[0]  # (B, nH, N, D)
        k = qkv[1]
        v = qkv[2]

        if self.use_rel_pos:
            q_flat = q.reshape(b * self.num_heads, n, self.head_dim)
            rel_h, rel_w = add_decomposed_rel_pos(q_flat, self.rel_pos_h, self.rel_pos_w, (h, w), (h, w))
            rel_h = rel_h.reshape(b, self.num_heads, n, h, 1)
            rel_w = rel_w.reshape(b, self.num_heads, n, 1, w)

            if n <= 2048:
                attn_bias = (rel_h + rel_w).reshape(b, self.num_heads, n, n)
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=attn_bias)
            else:
                # Chunk queries so global 128x128 (N=16384) attention stays bounded in RAM (~400 MB/chunk vs 6.4 GB).
                chunks = []
                step = self.global_attn_chunk_size
                for start in range(0, n, step):
                    end = min(start + step, n)
                    bias_chunk = (rel_h[:, :, start:end, :, :] + rel_w[:, :, start:end, :, :]).reshape(
                        b, self.num_heads, end - start, n
                    )
                    out_chunk = mx.fast.scaled_dot_product_attention(
                        q[:, :, start:end, :], k, v, scale=self.scale, mask=bias_chunk
                    )
                    chunks.append(out_chunk)
                out = mx.concatenate(chunks, axis=2)
        else:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)

        out = out.reshape(b, self.num_heads, h, w, self.head_dim).transpose(0, 2, 3, 1, 4).reshape(b, h, w, -1)
        return self.proj(out)


class SAMBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        window_size: int = 0,
        input_size: Tuple[int, int] = (64, 64),
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
        self.attn = SAMAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_rel_pos=True,
            input_size=input_size if window_size == 0 else (window_size, window_size),
        )
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = SAMMLPBlock(embedding_dim=dim, mlp_dim=int(dim * mlp_ratio))
        self.window_size = window_size

    def __call__(self, x: mx.array) -> mx.array:
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            _, h, w, _ = x.shape
            x, pad_hw = window_partition(x, self.window_size)
        x = self.attn(x)
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (h, w))
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


class SAMViTEncoder(nn.Module):
    def __init__(self, cfg: SAMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        grid = cfg.img_size // cfg.patch_size
        self.patch_embed = PatchEmbed(
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
            in_chans=cfg.in_chans,
            embed_dim=cfg.embed_dim,
        )
        self.pos_embed = mx.zeros((1, grid, grid, cfg.embed_dim))
        self._pos_cache: Dict[Tuple[int, int, str], mx.array] = {}

        self.blocks = [
            SAMBlock(
                dim=cfg.embed_dim,
                num_heads=cfg.num_heads,
                mlp_ratio=cfg.mlp_ratio,
                qkv_bias=cfg.qkv_bias,
                window_size=cfg.window_size if i not in cfg.global_attn_indexes else 0,
                input_size=(grid, grid),
                norm_eps=cfg.norm_eps,
            )
            for i in range(cfg.depth)
        ]

        self.neck = [
            nn.Conv2d(cfg.embed_dim, cfg.out_chans, kernel_size=1, stride=1, padding=0, bias=False),
            LayerNorm2d(cfg.out_chans, eps=cfg.norm_eps),
            nn.Conv2d(cfg.out_chans, cfg.out_chans, kernel_size=3, stride=1, padding=1, bias=False),
            LayerNorm2d(cfg.out_chans, eps=cfg.norm_eps),
        ]
        self.net_2 = nn.Conv2d(cfg.out_chans, cfg.downsample_channels[0], kernel_size=3, stride=2, padding=1, bias=False)
        self.net_3 = nn.Conv2d(
            cfg.downsample_channels[0], cfg.downsample_channels[1], kernel_size=3, stride=2, padding=1, bias=False
        )

    def _get_pos_embed(self, target_h: int, target_w: int) -> mx.array:
        key = (target_h, target_w, str(self.pos_embed.dtype))
        if key not in self._pos_cache:
            self._pos_cache[key] = bicubic_resize_nhwc(self.pos_embed, target_h, target_w, antialias=True)
        return self._pos_cache[key]

    def __call__(self, x: mx.array) -> mx.array:
        # x: (B, H, W, 3) NHWC
        x = self.patch_embed(x)
        x = x + self._get_pos_embed(x.shape[1], x.shape[2])
        for blk in self.blocks:
            x = blk(x)
        for layer in self.neck:
            x = layer(x)
        x = self.net_2(x)
        x = self.net_3(x)
        return x  # (B, H/64, W/64, 1024)


# ==============================================================================
# CLIP ViT-L Vision Tower
# ==============================================================================


class CLIPVisionEmbeddings(nn.Module):
    def __init__(self, cfg: CLIPConfig) -> None:
        super().__init__()
        self.embed_dim = cfg.hidden_size
        self.class_embedding = mx.zeros((self.embed_dim,))
        self.patch_embedding = nn.Conv2d(
            in_channels=cfg.in_chans,
            out_channels=self.embed_dim,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
            padding=0,
            bias=False,
        )
        num_patches = (cfg.image_size // cfg.patch_size) ** 2
        self.num_positions = num_patches + 1
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)
        self._pos_cache: Dict[Tuple[int, str], mx.array] = {}

    def _get_abs_pos(self, tgt_seq_len: int) -> mx.array:
        abs_pos = self.position_embedding.weight  # (257, 1024)
        src_patches = abs_pos.shape[0] - 1
        src_size = int(math.sqrt(src_patches))
        tgt_size = int(math.sqrt(tgt_seq_len - 1))
        if src_size == tgt_size:
            return abs_pos[None, :, :]

        key = (tgt_seq_len, str(abs_pos.dtype))
        if key not in self._pos_cache:
            cls_tok = abs_pos[:1, :]
            grid_pos = abs_pos[1:, :].reshape(1, src_size, src_size, self.embed_dim)
            resized = bicubic_resize_nhwc(grid_pos, tgt_size, tgt_size, antialias=True)
            resized = resized.reshape(tgt_size * tgt_size, self.embed_dim)
            self._pos_cache[key] = mx.concatenate([cls_tok, resized], axis=0)[None, :, :]
        return self._pos_cache[key]

    def __call__(self, pixel_values: Optional[mx.array], patch_embeds_nhwc: Optional[mx.array]) -> mx.array:
        if patch_embeds_nhwc is not None:
            b, h, w, c = patch_embeds_nhwc.shape
            patches = patch_embeds_nhwc.reshape(b, h * w, c)
        else:
            p = self.patch_embedding(pixel_values)
            b, h, w, c = p.shape
            patches = p.reshape(b, h * w, c)

        cls = mx.broadcast_to(self.class_embedding[None, None, :], (b, 1, c))
        embeddings = mx.concatenate([cls, patches], axis=1)
        embeddings = embeddings + self._get_abs_pos(embeddings.shape[1])
        return embeddings


class CLIPAttention(nn.Module):
    def __init__(self, cfg: CLIPConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size * 3, bias=True)
        self.out_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        b, l, _ = x.shape
        qkv = self.qkv_proj(x).reshape(b, l, 3, self.num_heads, self.head_dim).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.transpose(0, 2, 1, 3).reshape(b, l, -1)
        return self.out_proj(out)


class CLIPMLP(nn.Module):
    def __init__(self, cfg: CLIPConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=True)
        self.fc2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(quick_gelu(self.fc1(x)))


class CLIPTransformerBlock(nn.Module):
    def __init__(self, cfg: CLIPConfig) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.self_attn = CLIPAttention(cfg)
        self.layer_norm2 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.mlp = CLIPMLP(cfg)

    def __call__(self, x: mx.array) -> mx.array:
        h = x + self.self_attn(self.layer_norm1(x))
        return h + self.mlp(self.layer_norm2(h))


class CLIPTransformer(nn.Module):
    def __init__(self, cfg: CLIPConfig) -> None:
        super().__init__()
        self.layers = [CLIPTransformerBlock(cfg) for _ in range(cfg.num_layers)]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return x


class CLIPVisionModel(nn.Module):
    def __init__(self, cfg: CLIPConfig) -> None:
        super().__init__()
        self.embeddings = CLIPVisionEmbeddings(cfg)
        # Keep exact upstream spelling (`pre_layrnorm`) so safetensors keys match directly.
        self.pre_layrnorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.pre_layernorm_eps)
        self.transformer = CLIPTransformer(cfg)

    def __call__(self, pixel_values: Optional[mx.array], patch_embeds_nhwc: Optional[mx.array]) -> mx.array:
        x = self.embeddings(pixel_values, patch_embeds_nhwc)
        x = self.pre_layrnorm(x)
        return self.transformer(x)


class MlpProjector(nn.Module):
    def __init__(self, cfg: ProjectorConfig) -> None:
        super().__init__()
        if cfg.projector_type != "linear":
            raise ValueError(f"Unsupported projector_type: {cfg.projector_type}")
        self.layers = nn.Linear(cfg.input_dim, cfg.n_embed, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.layers(x)
