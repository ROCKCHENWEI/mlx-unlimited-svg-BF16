"""[INPUT] 配置、模型、图像预处理模块。
[OUTPUT] 导出 load_model、generate_svg 与配置类型。
[POS] 运行库的公共 Python 入口。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""

from .config import (
    CLIPConfig,
    LanguageConfig,
    ProjectorConfig,
    SAMConfig,
    UnlimitedSVGConfig,
)
from .model import UnlimitedSVGMLX, generate_svg, load_model, quantize_and_save
from .preprocess import (
    extract_svg,
    flatten_alpha,
    image_to_mlx,
    prepare_image,
    tokenize_multimodal_prompt,
)

__all__ = [
    "CLIPConfig",
    "LanguageConfig",
    "ProjectorConfig",
    "SAMConfig",
    "UnlimitedSVGConfig",
    "UnlimitedSVGMLX",
    "generate_svg",
    "extract_svg",
    "flatten_alpha",
    "image_to_mlx",
    "load_model",
    "prepare_image",
    "quantize_and_save",
    "tokenize_multimodal_prompt",
]
