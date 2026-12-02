# Unlimited SVG · MLX BF16

[English](README.md) · [M5 Max 性能测试](BENCHMARK.md) · [CPU 数值对照](parity/report.md)

![项目概念图。左侧是带纹理的港湾插画，右侧是重绘后的矢量形状](docs/assets/hero.jpg)

在 Apple Silicon Mac 上离线运行百度 Unlimited-SVG。运行库通过 MLX 和 Metal 读取原版 BF16 权重，将图片重绘为可编辑的 SVG。可以用 CLI 转换单张图，也可以通过 Python 一次加载模型，连续处理多张图片。生成的具名分组可用于素材设计和 MG 动画。

- 固定百度模型版本，校验权重文件、索引、配置和分词器的 SHA-256。
- 将图片转正、透明区合成白色，再等比补边到 2048 × 2048。
- 支持 UTF-8 流式输出和取消。检查嵌套 SVG 的根元素，校验通过后原子写入成品。
- 原始解码文本和统计可用于回查截断或解析失败。模型下载后可离线推理。

## 快速开始

已在 M5 Max、128 GiB 统一内存、arm64 macOS 和 Python 3.12.12 上验证。请用 [uv](https://docs.astral.sh/uv/) 配合 arm64 Python。

```sh
git clone https://github.com/ROCKCHENWEI/mlx-unlimited-svg-BF16.git
cd mlx-unlimited-svg-BF16
uv sync --frozen --python cpython-3.12.12-macos-aarch64-none
.venv/bin/hf download baidu/Unlimited-SVG \
  --revision b639846504cd82058351bd2db65da17c4a848b6c \
  --include '*.safetensors' '*.json' '*.py' 'LICENSE' \
  --local-dir model
OUT=$(mktemp -d "${TMPDIR:-/tmp}/unlimited-svg.XXXXXX")
.venv/bin/mlx-unlimited-svg --model model --quant bf16 \
  --image acceptance/inputs/02-zh-chart.png \
  --output-svg "$OUT/output.svg" --output-txt "$OUT/generation.txt" \
  --stats-json "$OUT/stats.json"
printf '%s\n' "$OUT"
```

权重下载约 6.67 GB。默认提示为 `<image> SVG:`，上下文上限为 32,768 token，最多生成 30,000 个新 token。三个输出路径须独立且未使用。退出码 0 表示成品已提交，1 表示生成未完成或 SVG 无效，2 表示输入或配置错误，130 表示取消。加 `--stream` 可从标准错误流查看生成过程。

Python 可通过 `load_model("model", quant="bf16")` 加载模型，再传入 `generate_svg(model, tokenizer, image)`。完整调用见[英文说明](README.md#quick-start)。

## 工作流程

![图片预处理、BF16 权重校验、MLX 推理、SVG 校验和分组导入的流程图](docs/assets/workflow.svg)

![本机生成的中文图表由 MultiplaneStudio 拆分为画片后导出](docs/assets/chart-multiplanestudio.png)

封面为项目概念图。上图是本机生成并在 MultiplaneStudio 导出的实测样例。此仓库提供推理库与验收工具。

## 实测与适用范围

[10 道 MG 动画素材挑战](acceptance/svg-capabilities/README.md)收录输入、原始 SVG、逐题判定和三镜头动效试拍。[玻璃卡与逐笔修复](acceptance/svg-capabilities/repairs/README.md)提供可编辑 SVG 和两段前后对照。[工作台 MG 修复与栅格实测](acceptance/field-mg/README.md)收录玻璃拆层、自动中心线、五段对照动效和工作台补丁。[逐笔写入时间线](acceptance/write-on/README.md)可逐笔编辑顺序、方向和时间，提供两个可重开的镜头工程及成片。

在 M5 Max 上，五张固定图片各跑四次，20 次均生成完整 SVG。简单图热推理用时 **1.33–2.36 秒**。复杂街景生成 **16,444 token**，热推理用时 **69.62 秒**。MLX 分配器峰值为 **12.47 GiB**。原始 BF16 权重逐位对照通过。不同推理后端的坐标、颜色和布局仍有差异，生产前应核实文字和分组。NVIDIA 用户可参考[百度官方 CUDA 推理路线](https://github.com/baidu/Unlimited-SVG#inference)。

项目基于 [vanch007 的 MLX 移植](https://github.com/vanch007/mlx-unlimited-svg)，保留 MIT 许可及上游历史。[百度原模型](https://huggingface.co/baidu/Unlimited-SVG) · [复测方法](BENCHMARK.md) · [许可证](LICENSE)
