# mlx_unlimited_svg/

> L2 | Parent: ../AGENTS.md

- __init__.py 导出 Python 公共接口。
- checkpoint.py 固定官方文件摘要，校验模型身份。
- cli.py 读取图片，原子提交原文、指标和成品。
- config.py 读取视觉塔与语言解码器配置。
- language.py 实现注意力、MoE、路由和 KV 缓存。
- mg_repair.py 通过玻璃卡片像素取样或线稿细化生成独立画片、SVG 与动效。
- model.py 映射并加载权重，串联编码与解码，按 UTF-8 边界回传正文。
- preprocess.py 规范化方向、透明色、画布与提示，解析 SVG 根。
- verify.py 从模型内存逐张量逆变换并核对 BF16 原始位值。
- vision.py 实现视觉塔与视觉投影。

[PROTOCOL]: Update this header on change, then check AGENTS.md
