# mlx-unlimited-svg

Native, zero-PyTorch **Apple Silicon MLX** port of [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (`3.34B` total / `~0.5B` active MoE: `DeepEncoder` `2048×2048` → `1,057` visual tokens + `DeepseekV2ForCausalLM` 12-layer 64-expert MoE).

## Pre-Quantized MLX Checkpoints (Hugging Face)

| Repository | Weights Size | Config | Avg Decode (M3 Max) | Step-0 Cosine vs PyTorch | Best For |
|---|---:|---|---:|---:|---|
| [`vanch007/Unlimited-SVG-MLX-8bit`](https://huggingface.co/vanch007/Unlimited-SVG-MLX-8bit) | `3.7G` (`3.65 GiB` weights) | `8-bit` (`g64`, `qe=True`) | **`202.5 tok/s`** | `0.9967` | **Recommended** quality/speed balance |
| [`vanch007/Unlimited-SVG-MLX-4bit`](https://huggingface.co/vanch007/Unlimited-SVG-MLX-4bit) | `2.7G` (`2.73 GiB` weights) | `4-bit` (`g64`, `qe=False`) | `181.2 tok/s` | `0.8541` | Compact disk size (`0.653s` cold load) |

> `load_model()` auto-detects `"quantization"` in `config.json` when loading pre-quantized HF checkpoints (pass `--quant 8-bit` or `--quant 4-bit` in the CLI to match the stats label).

## Highlights

- **Zero `torch` / `CUDA` / `transformers` at inference time**: Pure `mlx`, `numpy`, `safetensors`, `pillow`, and `tokenizers`.
- **Exact upstream multimodal pipeline**: EXIF transpose, white alpha compositing (`flatten_alpha`), `2048×2048` bicubic square letterbox padding `(127, 127, 127)`, `DeepEncoder` (`SAM ViT-B` + `CLIP ViT-L` + MLP projector → `1,057` visual embeddings), and `<image> SVG:` prompt formatting.
- **Native Apple Silicon GPU kernels**:
  - `SwitchGLU` via `mx.gather_mm` (`bf16`) and `mx.gather_qmm` (`8-bit` / `4-bit` / `4-bit-mixed`) with sorted prefill dispatch (`lhs_indices`).
  - Query-chunked `SAM` `128×128` global attention (`16,384` tokens, `chunk_size=1024`) avoiding `6.4 GB` single-tensor `attn_bias` spikes.
  - Double-buffered asynchronous decoding via `mx.async_eval` and pre-allocated growing `KVCache`.
- **Runs where PyTorch MPS cannot**: Native PyTorch MPS crashes on `2048×2048` (`NotImplementedError: aten::_upsample_bicubic2d_aa.out`), whereas this pure MLX port reaches **`202.5 tok/s` decode (`56.1×` PyTorch CPU)**, **`2.09s` avg TTFT (`144×` CPU)**, and **`3.64 GB` RSS (`-81.1%` vs `19.3 GB` CPU)** on M3 Max (`20/20` valid `<svg>` XML across 5 complexity tiers × 4 precisions).

## Benchmarks (Apple M3 Max, 128 GB)

5-image suite (`01_geometric_logo`, `02_architecture_diagram`, `03_scenic_badge`, `04_dense_chart`, `05_system_dashboard`):

| Mode / Backend | Valid XML | Vision (s) | Prefill (tok/s) | Avg TTFT (s) | Avg Decode (tok/s) | Peak MLX (GB) | Peak RSS (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure MLX `8-bit`** | `5 / 5` | `1.56 – 1.70` (avg `1.64`) | `2,226 – 2,695` (avg `2,477`) | `2.09` | **`202.5`** (`172.3–237.3`) | `9.905` | `3.639` |
| **Pure MLX `4-bit-mixed`** | `5 / 5` | `1.56 – 1.81` (avg `1.72`) | `2,186 – 2,355` (avg `2,276`) | `2.21` | `194.1` (`179.2–212.4`) | **`8.777`** | `3.634` |
| **Pure MLX `4-bit`** (`qe=False`) | `5 / 5` | `1.70 – 1.83` (avg `1.74`) | `2,232 – 2,395` (avg `2,318`) | `2.22` | `181.2` (`175.3–191.2`) | `8.982` | **`3.606`** |
| **Pure MLX `bf16`** | `5 / 5` | `1.87 – 2.08` (avg `1.99`) | `1,891 – 2,642` (avg `2,353`) | `2.46` | `126.9` (`119.3–132.6`) | `12.465` | `3.669` |
| **PyTorch CPU `bf16`** (`32-tok` probe) | — | `275.45` | `42.8` | `300.21` | `3.61` | — | `19.304` |
| **PyTorch MPS `bf16`** | Fail | — | — | — | — | — | — |

### 4-Bit Embedding Repetition-Loop Finding

Quantizing `embed_tokens` and `lm_head` (`129,280 × 1,280`) to 4-bit drops step-0 logit cosine similarity to `0.787` and triggers a `14,606`-token `<g id="...-b6-b6-...">` repetition loop on `04_dense_chart.png`. Keeping `embed_tokens` and `lm_head` in `bf16` (`quantize_embeddings=False`, default for `4-bit`) or `8-bit` (`4-bit-mixed`) eliminates the loop completely (`5/5` valid XML).

## Installation

```bash
git clone https://github.com/vanch007/mlx-unlimited-svg.git
cd mlx-unlimited-svg
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
```

Optional parity/benchmark dev dependencies (`torch`, `torchvision`, `transformers`, `pytest`):

```bash
uv pip install --python .venv/bin/python pytest torch==2.6.0 torchvision==0.21.0 transformers==4.46.3 accelerate
```

## CLI Usage

```bash
# Quickstart using the pre-quantized 8-bit Hugging Face checkpoint (recommended)
mlx-unlimited-svg \
  --model vanch007/Unlimited-SVG-MLX-8bit \
  --image test_images/03_scenic_badge.png \
  --quant 8-bit \
  --output-svg badge.svg \
  --stream

# Or run from the compact 2.7 GB 4-bit Hugging Face checkpoint
mlx-unlimited-svg \
  --model vanch007/Unlimited-SVG-MLX-4bit \
  --image test_images/05_system_dashboard.png \
  --quant 4-bit \
  --output-svg dashboard.svg

# Quantize and export locally directly from upstream baidu/Unlimited-SVG
mlx-unlimited-svg \
  --model baidu/Unlimited-SVG \
  --quant 8-bit \
  --save-quantized models/Unlimited-SVG-MLX-8bit
```

## Python API

```python
from mlx_unlimited_svg import generate_svg, load_model

model, tokenizer, cfg, _ = load_model("vanch007/Unlimited-SVG-MLX-8bit")
result = generate_svg(model, tokenizer, "test_images/01_geometric_logo.png", temperature=0.0)
assert result.xml_valid
print(result.svg)
```

## Verification & License

- **Unit & integration tests**: `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -v tests/test_mlx_unlimited_svg.py` (`8 passed`).
- **Parity & benchmarks**: See [BENCHMARK.md](BENCHMARK.md), [outputs/parity_report.json](outputs/parity_report.json), and [outputs/benchmark_summary.json](outputs/benchmark_summary.json).
- **License**: MIT License ([LICENSE](LICENSE)), preserving upstream attribution to [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (`Copyright (c) 2026 Baidu`).
