# MG 素材修复 · 工作台实测

**MultiplaneStudio → 场景图层 → ＋ → 修复 MG 素材**

**English.** The workbench now has two local repair tools. Glass repair samples isolated fills in an RGBA image and imports the reconstructed cards as separate transparent plates. Write-on extracts geometric centerlines from raster line art and exports an SVG and animated WebP. Five raster inputs were compared with offline M5 Max BF16 output. An opaque Opus motion frame requires manually estimated opacity. The three Lucide samples needed no path, endpoint, or sequence hints.

## 工作台流程

| 目标 | 操作 | 产物 |
| --- | --- | --- |
| 独立玻璃卡片 | 按从后到前的顺序拖框，在单张卡的纯色区域取样。可调圆角。取样周围 5 × 5 像素需避开其他卡片。 | 独立透明 PNG、分组 SVG、WebP 动效与报告。预览后可整批加入镜头。 |
| 逐笔写入 | 载入线稿，点生成修复稿。默认阈值 64，可在 1–255 内调整。 | 具名 SVG 中心线、WebP 逐笔预览和报告。SVG 和 WebP 可下载。 |

卡片模式要求图框外能找到完全透明的像素，且取样点有可读 alpha。工作台按已有版本号先试算，再提交整批画片。逐笔模式根据 alpha 或边缘底色分离笔画，细化到单像素骨架，并在交叉点拆段。预览按路径起点位置排序并沿路径长度写入。这一轮验收覆盖逐笔预览和文件导出。后续版本可采用中心线并在工作台中逐笔编排。[逐笔时间线与两个可编辑镜头](../write-on/README.md)

两项修复在 CPU 上运行。模型转换入口仍可用于一般图像。源图、候选和报告按独立任务归档。

## 五份新输入

已在 M5 Max 上关闭网络运行原版 BF16。五次生成全部以 EOS 结束，SVG 均可解析。对照脚本核对输入 SHA-256、官方权重摘要和模型版本。每段动效 2.88 秒。左侧保留 BF16 输出，右侧使用修复结果。

| 输入 | 实测结果 | 前后对照 |
| --- | --- | --- |
| [透明卡片交付样张](inputs/glass-alpha-handoff.png) | 自制分层正控。两卡填色与交叠处的 8 位 alpha 为 **92、139、181**，修复后的 PNG 重组和 SVG 渲染均吻合。BF16 SVG 三点均为 **255**。拉开两卡后，原交叠区测试点从 **181** 降至 **92**。 | [动效](results/glass-alpha-handoff/comparison.webp) · [采样](results/glass-alpha-handoff/checks.json) |
| [Opus Glass UI Cards](inputs/opus-glass.png) | 真实 MG 动画的画廊成片。自动模式拒绝恢复 alpha。右侧以人工估值演示可移动的填色层，卡内文字、变形及模糊仍需原始分层。 | [动效](results/opus-glass/comparison.webp) · [拒绝记录](results/opus-glass/auto-rejected.txt) · [估值](results/opus-glass/report.json) |
| [Lucide Route](inputs/lucide-route.png) | 3 条中心线，终帧原图墨迹覆盖 **100%**，采用浅色底 PNG。 | [动效](results/lucide-route/comparison.webp) · [逐帧数据](results/lucide-route/checks.json) |
| [Lucide Fingerprint](inputs/lucide-fingerprint.png) | 9 条中心线，含独立小点。终帧原图墨迹覆盖 **99.58%**。 | [动效](results/lucide-fingerprint/comparison.webp) · [逐帧数据](results/lucide-fingerprint/checks.json) |
| [Lucide Workflow](inputs/lucide-workflow.png) | 3 条中心线，含两个圆角环和连接线。终帧原图墨迹覆盖 **100%**。 | [动效](results/lucide-workflow/comparison.webp) · [逐帧数据](results/lucide-workflow/checks.json) |

![卡片前后对照，左侧的固定交叠片留在原位，右侧卡片独立透明](results/glass-alpha-handoff/comparison.webp)

![指纹前后对照，左侧为遮罩扫出 BF16 图形，右侧沿自动中心线逐笔写入](results/lucide-fingerprint/comparison.webp)

透明样张用来验证分层功能。它包含两张有边缘和高光的卡片。运行时仅输入 PNG、看图描框及取样点。修复输出为底色画片。Opus 取自公开动画画廊三连帧的中间帧，采用目测矩形标注。Lucide 的真实生产图标以 384 × 384 像素栅格作为输入。中心线模块只读取 PNG 和阈值。未输入原矢量的路径、锚点、宽度或绘制顺序。[Opus 原动画](https://govindusasanka.github.io/opus-motion-library/motion/glass-ui-cards/) · [Lucide 图标库](https://lucide.dev/) · [素材许可](notices/)

遮罩扫出的 BF16 线稿作为左侧基线。右侧从空画面沿提取的中心线逐段绘制。墨迹覆盖以原图为分母，在上下左右 2 像素的邻域内双向比对修复 SVG 渲染，三张的反向匹配均为 100%。单看终帧，BF16 指纹原图覆盖为 100%。指纹样本的改进是提供可驱动笔尖的路径，终帧存在轻微形状误差。

## 复跑

在已安装本项目的环境中直接运行修复模块。以透明卡片样张为例，从仓库根目录执行：

```bash
mkdir -p runs
.venv/bin/python -c 'import json; from pathlib import Path; p=Path("acceptance/field-mg/annotations.json"); Path("runs/glass-spec.json").write_text(json.dumps(json.loads(p.read_text())["glass-alpha-handoff"]))'
.venv/bin/python -m mlx_unlimited_svg.mg_repair \
  --input acceptance/field-mg/inputs/glass-alpha-handoff.png \
  --spec runs/glass-spec.json --output runs/glass-repair
```

完整对照需要先获取仓库 README 指定的官方 BF16 权重。为每次运行选择新输出目录。

```bash
sandbox-exec -p '(version 1) (allow default) (deny network*)' \
  .venv/bin/python acceptance/bench.py acceptance/field-mg/inputs/*.png \
  --runs 1 --output runs/field-bf16
.venv/bin/python acceptance/field-mg/measure.py runs/field-bf16 runs/field-compared
```

使用单独的 MultiplaneStudio 工作区时，从其根目录应用[工作台补丁](multiplane-mg-repair.patch)。将环境变量 `MLX_MG_REPAIR_PYTHON` 设为装有该模块的 Python 解释器路径。用 `python -m mlx_unlimited_svg.mg_repair --help` 确认入口，再运行 `npm test`、`npm run build` 和 `npm run dev`。补丁应用前用 `git apply --check <补丁路径>`，应用时用 `git apply <补丁路径>`。需要回退时先检查，再反向应用补丁。原有镜头无需迁移。

工作台通过 34 项测试和构建。用真实 Python 和隔离数据库提交了五个像素样本。玻璃画片整批采用后关闭服务并重新打开，两张透明 PNG 均随镜头保留。真实浏览器也验证了拖框、取样、预览、采用、刷新和阈值变更。现有镜头在部署前后的状态响应摘要一致。

## Adversarial Review

- **透明度证据。** 独立 alpha 的结论只覆盖有透明背景、无交叠取样、均匀填色的卡片。背景已压平时，仅接受显式估值。取自合成图的颜色重新叠加会变化。模糊、文字、高光、边缘材质和透视需保留原始设计层。
- **线条拓扑。** 静帧可恢复笔画几何的一种解释。交叉点拆段及方向依赖位置。高对比线稿适用，实心区、纹理和相邻线条需要裁切或调整阈值。SVG 用实色描边，适合展示轮廓，原始笔压和透明度需另行编辑。
- **工程各状态。** 未通过的输出不会成为可采用候选。采用前检查工程版本，整批提交。源图与修复稿都留在任务目录。发布只包含公开素材、自制样张、输出及便携补丁。
- **验收证据。** 透明纠错同时测单层、合成和位移。逐笔检查 SVG 终态及动效逐帧墨迹。片源哈希锁定 BF16 对照，避免误接旧结果。按这些条件放行。
