# Unlimited SVG · MLX BF16

arm64 macOS + Python 3.12 + MLX/Metal + safetensors.

| Path | Responsibility |
| --- | --- |
| mlx_unlimited_svg/ | BF16 模型运行、Metal 生成、公共 CLI/API 与 MG 资产修复。 |
| tests/ | Regressions and zero-sum CPU comparison. |
| acceptance/ | Public test inputs, fixed-prefix examples and reproducible M5 benchmark. |
| parity/ | PyTorch CPU and MLX numerical comparison. |
| docs/assets/ | Bilingual README artwork, workflow and chart export. |
| scripts/, outputs/, test_images/ | Inherited upstream fixture tools and results. |

Run `.venv/bin/python -m pytest -q`. Acquire the original checkpoint separately and keep credentials, weights and local outputs out of Git.
