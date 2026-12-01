# Unlimited-SVG Apple Silicon MLX Benchmark & Parity Report

- **Hardware**: Apple M3 Max, 128 GB Unified Memory, macOS (`mlx==0.32.5`, `torch==2.6.0`, `transformers==4.46.3`)
- **Model**: `baidu/Unlimited-SVG` (`6.67 GB` BF16 safetensors; `2.7 GB` compact MLX 4-bit checkpoint)
- **GPU Contention Disclosure**: Parallel background jobs (`mlx-gigaam` and `omlx` merge scripts) ran on the shared workstation during portions of the session; the final 5-image x 4-precision MLX benchmark suite (`benchmark_summary.json`) ran after `mlx-gigaam` and `merge_unbound` exited, while an idle background `retime.py` (`0.0%` CPU) remained resident. A separate isolated `4-bit` cold-load probe ran after export.

---

## 1. PyTorch vs Pure MLX Numerical Parity

Reference: PyTorch CPU `bfloat16` (`attn_implementation="eager"`) on `test_images/01_geometric_logo.png` (`2048×2048`, `1057` visual tokens, `1060` prompt tokens).

| Component / Stage | Precision | Max Abs Diff | Mean Abs Diff | Cosine Sim | Top-1 Token (`127993` = `<svg`) |
|---|---|---:|---:|---:|---|
| Bicubic `64→128` (`antialias=True`) | FP32 | `9.54e-7` | `3.88e-8` | `0.99999999999995` | — |
| Linear 1D `127→255` | FP32 | `7.27e-6` | `2.75e-8` | `0.99999999999997` | — |
| Image preprocess (`2048×2048`) | BF16 | `0.0` | `0.0` | `1.0` | — |
| `SAM ViT-B` output | FP32 (diag) | `7.41e-6` | `1.44e-7` | `0.999999999997` | — |
| `SAM ViT-B` output | BF16 | `0.015625` | `0.000667` | `0.999942` | — |
| `CLIP ViT-L` output | FP32 (diag) | `0.001829` | `2.83e-6` | `0.9999999991` | — |
| `CLIP ViT-L` output | BF16 | `1.5625` | `0.010921` | `0.995559` | — |
| `DeepEncoder` (`1057` tokens) | BF16 | `0.8564` | `0.004971` | `0.996679` | — |
| Step-0 LM logits (`129,280` vocab) | `bf16` | `1.000` | `0.1659` | `0.998364` | Match (`<svg`, `3/5` top-5) |
| Step-0 LM logits (`129,280` vocab) | `8-bit` | `1.250` | `0.2364` | `0.996698` | Match (`<svg`, `3/5` top-5) |
| Step-0 LM logits (`129,280` vocab) | `4-bit-mixed` | `8.023` | `1.2286` | `0.906741` | Match (`<svg`, `2/5` top-5) |
| Step-0 LM logits (`129,280` vocab) | `4-bit` (`qe=False`) | `10.209` | `1.5292` | `0.854138` | Match (`<svg`, `2/5` top-5) |

- **PyTorch MPS status on `2048×2048`**: Native MPS fails with `NotImplementedError: The operator 'aten::_upsample_bicubic2d_aa.out' is not currently implemented for the MPS device.`

---

## 2. M3 Max Performance & Memory Summary

### Aggregate Across 5 Diverse Test Images (`01` Logo, `02` Diagram, `03` Badge, `04` Dense Chart, `05` Dashboard)

| Mode / Backend | Valid XML | Vision (s) | Prefill (tok/s) | TTFT (s) | Decode (tok/s) | Peak MLX (GB) | Peak RSS (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure MLX `bf16`** | `5 / 5` | `1.87 – 2.08` (avg `1.99`) | `1,891 – 2,642` (avg `2,353`) | `2.29 – 2.62` | `119.3 – 132.6` (avg `126.9`) | `12.465` | `3.669` |
| **Pure MLX `8-bit`** | `5 / 5` | `1.56 – 1.70` (avg `1.64`) | `2,226 – 2,695` (avg `2,477`) | `1.98 – 2.18` | **`172.3 – 237.3` (avg `202.5`)** | `9.905` | `3.639` |
| **Pure MLX `4-bit-mixed`** | `5 / 5` | `1.56 – 1.81` (avg `1.72`) | `2,186 – 2,355` (avg `2,276`) | `2.07 – 2.31` | `179.2 – 212.4` (avg `194.1`) | **`8.777`** | `3.634` |
| **Pure MLX `4-bit`** (`qe=False`) | `5 / 5` | `1.70 – 1.83` (avg `1.74`) | `2,232 – 2,395` (avg `2,318`) | `2.16 – 2.31` | `175.3 – 191.2` (avg `181.2`) | `8.982` | **`3.606`** |
| **PyTorch CPU `bf16`** (`01` 32-tok probe) | — | `275.45` | `42.8` | `300.21` | `3.61` | — | `19.304` |
| **PyTorch MPS `bf16`** | Fail | — | — | — | — | — | — |

### Sustained Multi-Thousand-Token Runs (`04_dense_chart` ~1.6–1.7k tok, `05_system_dashboard` ~2.1–2.3k tok)

| Image | Mode | Gen Tokens | Vision (s) | Prefill (tok/s) | TTFT (s) | Decode (tok/s) | Total (s) | XML Valid |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `04_dense_chart.png` | `bf16` | `1,712` | `1.934` | `2,244.5` | `2.417` | `132.56` | `15.32` | `true` |
| `04_dense_chart.png` | `8-bit` | `1,712` | `1.626` | `2,638.1` | `2.051` | **`187.72`** | `11.17` | `true` |
| `04_dense_chart.png` | `4-bit-mixed` | `1,569` | `1.690` | `2,228.4` | `2.190` | `182.63` | `10.78` | `true` |
| `04_dense_chart.png` | `4-bit` (`qe=False`) | `1,653` | `1.698` | `2,395.0` | `2.165` | `176.20` | `11.54` | `true` |
| `05_system_dashboard.png` | `bf16` | `2,139` | `1.869` | `2,621.8` | `2.292` | `119.32` | `20.21` | `true` |
| `05_system_dashboard.png` | `8-bit` | `2,213` | `1.556` | `2,694.5` | `1.978` | **`193.36`** | `13.42` | `true` |
| `05_system_dashboard.png` | `4-bit-mixed` | `2,336` | `1.815` | `2,327.4` | `2.306` | `179.21` | `15.33` | `true` |
| `05_system_dashboard.png` | `4-bit` (`qe=False`) | `2,345` | `1.697` | `2,300.9` | `2.187` | `175.33` | `15.56` | `true` |

### Key Quantization & Architectural Findings

1. **`8-bit` is the quality/speed sweet spot**: Nearly lossless vs `bf16` (`cosine_sim = 0.9967`), visually indistinguishable SVG geometry across all 5 images (and on upstream `assets/logo.png`, `1,872` tokens), while decoding **1.5–1.6× faster** (`~188–237 tok/s`) with `~2.56 GB` lower peak MLX memory.
2. **`4-bit` embedding sensitivity on `0.5B`-active MoE**: Quantizing `embed_tokens` + `lm_head` (`129,280 × 1280`) to 4-bit dropped step-0 logit cosine similarity to `0.787` and caused a repetition loop (`14,606` tokens) on `04_dense_chart.png`. Keeping `embed_tokens` and `lm_head` in `bf16` (`quantize_embeddings=False`, now default for `4-bit`) or `8-bit` (`4-bit-mixed`) restored `5/5` XML-valid SVG generation while shrinking disk weight size from `6.67 GB` to `2.7 GB` (`0.653s` cold load).
3. **SAM 2048×2048 memory footprint**: Peak MLX memory (`8.78 – 12.47 GB`) is dominated by `SAMViTEncoder` `128×128` global attention (`4` layers), which runs once during vision encoding before `mx.clear_cache()` frees temporary buffers prior to decoding.
