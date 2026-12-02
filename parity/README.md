# M5 本地 BF16 推理数值对照

本目录把百度 PyTorch CPU eager 路径和本机 MLX Metal 推理放在相同输入下比较。原始模型位于同级 `model/`。Metal 端复用仓库根目录的 `.venv`。正式汇总在 `report.md` 和 `comparison.json`。

## 环境与复跑

先按[快速开始](../README.md#quick-start)下载权重，再按[基准的素材下载步骤](../BENCHMARK.md#reproduce)准备街景和教师 SVG。从本目录执行下列命令。CPU 端使用 arm64 Python 3.12.12。

```sh
uv venv --python cpython-3.12.12-macos-aarch64-none .venv
uv pip install --python .venv/bin/python -r requirements-cpu.txt
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/.hf"
mkdir -p evidence
run="$(mktemp -d "$PWD/evidence/retest.XXXXXX")"
.venv/bin/python probe_cpu.py vision --out "$run/cpu"
.venv/bin/python probe_cpu.py decoder --out "$run/cpu"
../.venv/bin/python probe_mlx.py --out "$run/mlx"
.venv/bin/python compare.py --cpu "$run/cpu" --mlx "$run/mlx" --out "$run"
```

初次部署安装依赖后，默认运行只读取本地权重。一次完成的阶段会保留证据，重复测试用新的 `--out`。将同一个 CPU 输出目录传给其 vision 和 decoder 两阶段。通过 `compare.py --cpu CPU目录 --mlx MLX目录 --out 汇总目录` 汇总。权重逆映射可通过根目录的 `verify-svg-weights` 命令复测。公开仓库保留汇总，原始中间张量和运行日志由本地复跑产生。

## 实验定义

- 输入为 `acceptance/inputs/03-city.jpg`，教师文本是同图官方展示的 `official-city.svg`。前缀根据模型 tokenizer 编码全部文本，再取前 10,032 个输出 token。输入提示 `<image> SVG:` 占 1,060 个位置。
- CPU 按百度发布 README 做 EXIF、合白、双三次缩放与补灰。使用官方 `BasicImageTransform` 和模型主体的预填充前向。CPU 进程只在此调用域内把 `Tensor.cuda()` 的 mask 设备选择映射到 CPU。视觉模型、投影、标记、路由、LM head 及语言层均来自官方模块。CPU 不启用 CUDA autocast。
- CPU 模型加载会报告 `vision_model.embeddings.position_ids` 缺少权重项。它是由官方初始化为顺序 arange 的整数缓冲区，程序在模型加载后校验值。
- 两端分别保存前处理摘要与 SAM、CLIP、投影器、最终视觉向量。独立词元化后核对完整输入 ID 与教师 token SHA-256。
- 从共同前缀产生的预测比较覆盖位置 0 至 10,032。在前 32 步逐 token 推进，再用分块推到深位置。保存全部位置的首选和次选 token、二者 logits。固定位置另外保存全部 129,280 个词项 logits，用于余弦、RMSE、最大误差。
- MLX 将图像提示和 10,032 个输出 token 一次性送入无缓存前向；CPU 还在第 32 步重算无缓存结果。各自核对缓存预测。独立贪心轨迹另作 128 步，不注入官方展示文本。
- 同一词项若与另一项并列，在两端均以最低索引优先。双边前二间隙为 1、2、4 等切分只描述数值分布，不能解释为概率。
- 当需要定位视觉差异，可运行 `../.venv/bin/python probe_mlx.py --cpu-vision evidence/cpu/vision.npz --out evidence/mlx-cpu-vision`，将 CPU 的视觉向量注入同一 MLX 解码器。再运行 `.venv/bin/python compare.py --cpu-vision --mlx evidence/mlx-cpu-vision --out evidence/cross`。

## 补充检查

下列诊断脚本读取 `evidence/cpu/` 和 `evidence/mlx/`。若使用上节的新运行目录，请先将其中两份结果复制到对应路径，或从探针运行开始使用这两个路径。

```sh
../.venv/bin/python diagnose_mlx.py
```

`evidence/stage-and-cache-controls.json` 保存 CPU SAM 特征注入 MLX CLIP、CPU 两路特征注入 MLX projector 的对照。另从绝对长度 1,279 和 11,007 开始逐次增加 1 个 token，跨过 MLX 的 KV 缓存容量边界，在每一步校对全前缀重算结果。

## 状态恢复与短样本

城市 CPU 解码对每个 1,024-token 区间保存一次 KV 快照。进程中断后，以相同模型、图片、教师、输出目录和参数重新运行 decoder。仅对此中断恢复使用原目录。脚本核对前处理、教师 token、长度、分块和 PyTorch 版本后恢复。完整证据写入后，脚本清除临时快照。

短样本使用 `acceptance/bench-m5/{01-logo,02-zh-chart}/cold/output.svg` 作为共同前缀，长度分别为 411 和 386，自由生成上限为 768。将两端输出存入 `evidence/<名称>/{cpu,mlx}/`，再用 `.venv/bin/python short_cases.py` 从归档生成比对报告。

城市归档的完整汇总包含 CPU 视觉注入及边界控制：
```sh
.venv/bin/python compare.py --mixed evidence/mlx-cpu-vision --controls evidence/stage-and-cache-controls.json
```



对标志的两个坐标排名分歧，运行 `gap_layers.py cpu`、`gap_layers.py mlx` 和 `gap_layers.py summary`（分别使用 CPU、MLX 和 CPU Python）。两端使用完全相同的 CPU 视觉张量、教师文字和一个无缓存全前缀。每层保存所查位置的隐藏态与路由专家，用于区别输入变化、缓存变化和语言侧的数值变化。

`layer_control.py cpu|mlx` 在第八层固定完整 CPU 入口。随后用 `attention_control.py cpu|mlx` 固定 CPU 的 Q、K、V 或 MLP 入口。三组诊断都位于 `evidence/01-logo/gap-layers/`。融合与显式 BF16 注意力只在诊断进程比较。

数值对照的 CPU 运行跨越了机器休眠，且运行过并发诊断。此处的日志时长不用于 CPU/Metal 性能对比。自由生成的独立 M5 计时见 `../BENCHMARK.md`。
