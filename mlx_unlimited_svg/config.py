"""[INPUT] 官方 config.json。
[OUTPUT] 解析视觉塔、解码器与图像尺寸。
[POS] 供模型构造与预处理读取的配置。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple


@dataclass
class SAMConfig:
    img_size: int = 1024
    patch_size: int = 16
    in_chans: int = 3
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    out_chans: int = 256
    qkv_bias: bool = True
    window_size: int = 14
    global_attn_indexes: Tuple[int, ...] = (2, 5, 8, 11)
    downsample_channels: Tuple[int, int] = (512, 1024)
    norm_eps: float = 1e-6


@dataclass
class CLIPConfig:
    image_size: int = 224
    patch_size: int = 14
    in_chans: int = 3
    hidden_size: int = 1024
    num_layers: int = 24
    num_heads: int = 16
    intermediate_size: int = 4096
    layer_norm_eps: float = 1e-5
    pre_layernorm_eps: float = 1e-5


@dataclass
class ProjectorConfig:
    projector_type: str = "linear"
    input_dim: int = 2048
    n_embed: int = 1280


@dataclass
class LanguageConfig:
    vocab_size: int = 129280
    hidden_size: int = 1280
    intermediate_size: int = 6848
    moe_intermediate_size: int = 896
    num_hidden_layers: int = 12
    num_attention_heads: int = 10
    num_key_value_heads: int = 10
    n_shared_experts: int = 2
    n_routed_experts: int = 64
    num_experts_per_tok: int = 6
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    routed_scaling_factor: float = 1.0
    norm_topk_prob: bool = False
    scoring_func: str = "softmax"
    topk_method: str = "greedy"
    n_group: int = 1
    topk_group: int = 1
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: Dict[str, Any] | None = None
    attention_bias: bool = False
    use_mla: bool = False
    bos_token_id: int = 0
    eos_token_id: int = 1
    hidden_act: str = "silu"

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


@dataclass
class UnlimitedSVGConfig:
    sam: SAMConfig = field(default_factory=SAMConfig)
    clip: CLIPConfig = field(default_factory=CLIPConfig)
    projector: ProjectorConfig = field(default_factory=ProjectorConfig)
    language: LanguageConfig = field(default_factory=LanguageConfig)
    image_size: int = 2048
    patch_size: int = 16
    downsample_ratio: int = 4
    image_token_id: int = 128815
    image_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    quantization: Dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UnlimitedSVGConfig":
        lang_raw = data.get("language_config", data)
        vis_raw = data.get("vision_config", {})
        width_raw = vis_raw.get("width", {})
        sam_raw = width_raw.get("sam_vit_b", {})
        clip_raw = width_raw.get("clip-l-14-224", {})
        proj_raw = data.get("projector_config", {})

        sam_cfg = SAMConfig(
            img_size=int(vis_raw.get("image_size", 1024)),
            patch_size=int(sam_raw.get("patch_size", 16)),
            embed_dim=int(sam_raw.get("width", 768)),
            depth=int(sam_raw.get("layers", 12)),
            num_heads=int(sam_raw.get("heads", 12)),
            out_chans=int(sam_raw.get("out_chans", 256)),
            window_size=int(sam_raw.get("window_size", 14)),
            global_attn_indexes=tuple(sam_raw.get("global_attn_indexes", [2, 5, 8, 11])),
            downsample_channels=tuple(sam_raw.get("downsample_channels", [512, 1024])),
        )
        clip_width = int(clip_raw.get("width", 1024))
        clip_cfg = CLIPConfig(
            image_size=int(clip_raw.get("image_size", 224)),
            patch_size=int(clip_raw.get("patch_size", 14)),
            hidden_size=clip_width,
            num_layers=int(clip_raw.get("layers", 24)),
            num_heads=int(clip_raw.get("heads", 16)),
            intermediate_size=clip_width * 4,
        )
        proj_cfg = ProjectorConfig(
            projector_type=str(proj_raw.get("projector_type", "linear")),
            input_dim=int(proj_raw.get("input_dim", 2048)),
            n_embed=int(proj_raw.get("n_embed", lang_raw.get("hidden_size", 1280))),
        )
        lang_cfg = LanguageConfig(
            vocab_size=int(lang_raw.get("vocab_size", 129280)),
            hidden_size=int(lang_raw.get("hidden_size", 1280)),
            intermediate_size=int(lang_raw.get("intermediate_size", 6848)),
            moe_intermediate_size=int(lang_raw.get("moe_intermediate_size", 896)),
            num_hidden_layers=int(lang_raw.get("num_hidden_layers", 12)),
            num_attention_heads=int(lang_raw.get("num_attention_heads", 10)),
            num_key_value_heads=int(lang_raw.get("num_key_value_heads", 10)),
            n_shared_experts=int(lang_raw.get("n_shared_experts", 2)),
            n_routed_experts=int(lang_raw.get("n_routed_experts", 64)),
            num_experts_per_tok=int(lang_raw.get("num_experts_per_tok", 6)),
            first_k_dense_replace=int(lang_raw.get("first_k_dense_replace", 1)),
            moe_layer_freq=int(lang_raw.get("moe_layer_freq", 1)),
            routed_scaling_factor=float(lang_raw.get("routed_scaling_factor", 1.0)),
            norm_topk_prob=bool(lang_raw.get("norm_topk_prob", False)),
            scoring_func=str(lang_raw.get("scoring_func", "softmax")),
            topk_method=str(lang_raw.get("topk_method", "greedy")),
            n_group=int(lang_raw.get("n_group", 1)),
            topk_group=int(lang_raw.get("topk_group", 1)),
            max_position_embeddings=int(lang_raw.get("max_position_embeddings", 32768)),
            rms_norm_eps=float(lang_raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(lang_raw.get("rope_theta", 10000.0)),
            rope_scaling=lang_raw.get("rope_scaling"),
            attention_bias=bool(lang_raw.get("attention_bias", False)),
            use_mla=bool(lang_raw.get("use_mla", False)),
            bos_token_id=int(lang_raw.get("bos_token_id", 0)),
            eos_token_id=int(lang_raw.get("eos_token_id", 1)),
            hidden_act=str(lang_raw.get("hidden_act", "silu")),
        )
        return cls(
            sam=sam_cfg,
            clip=clip_cfg,
            projector=proj_cfg,
            language=lang_cfg,
            quantization=data.get("quantization"),
        )

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> "UnlimitedSVGConfig":
        cfg_path = Path(model_dir) / "config.json"
        with cfg_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
