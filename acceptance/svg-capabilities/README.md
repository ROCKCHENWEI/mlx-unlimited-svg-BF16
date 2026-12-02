# 10 道 MG 动画素材挑战 · MG asset challenges

![10 对参考底稿与 BF16 模型 SVG 渲染](results/comparison.jpg)

这组验收从十种 MG 镜头出发。每题先明确要独立控制的物件，再用模型把一张 1024 × 576 PNG 转成 SVG。检查覆盖文字、形状、引用、透明度和分组，并用 MultiplaneStudio 的 SVG 栅格器试拆每题的目标组。评分针对对应的动画任务。SVG 完整且能渲染是所有题目的基础检查。

**结果为 10/10 出图，5 题满足指定素材条件，3 题需要人工修改，2 题未满足关键条件。** 单次装载原版 BF16 权重，用同一进程依次推理。macOS 禁网沙盒、M5 Max 40 核／128 GiB、MLX 0.32.5、2048² 单全局视图、贪心解码。10 次均到达 EOS，均通过 XML 校验，无缺失的本地引用。首次模型加载 2.68 秒，十图推理共 37.61 秒，单图中位数 2.84 秒。计时包含该次图像推理与 SVG 提取，渲染和动画合成另行执行。

**English.** Ten original raster fixtures cover motion graphics tasks such as a staged logo reveal, kinetic type, data animation, articulated character parts and city parallax. All ten runs produced valid and renderable SVG. Five met the specified asset requirements, three need edits, and two missed their primary requirement. The animated preview uses named plates from three actual outputs. It was authored after inference using the MultiplaneStudio opacity sampler.

## 分题结果

| 镜头任务 | 用时 / 新 token | 结果与证据 |
| --- | ---: | --- |
| 01 徽标入场。圆环、镂空徽记、名称和副标题分段亮起 | 1.97 s / 348 | **通过。** 三个圆保留为描边图元，徽记用 even-odd 填充保留孔洞，名称、副标题和徽记各有独立组。 |
| 02 动态标题。两行分别入场并保留近形汉字 | 2.72 s / 555 | **部分通过。** 两行能拆分，字符有独立文本元素。第二行的「巿」被识别成「市」。 |
| 03 数据动效。先显示成对柱条，再揭示数值 | 2.42 s / 489 | **通过。** 四个中文类目及八个数值正确。柱条和数值可分组，并制作了先后显现的试拍。单柱增长需要在矢量级继续组织子路径。 |
| 04 路径流程。直线路径、反馈回路和异常支路依次高亮 | 2.96 s / 652 | **通过。** 三类连线各有独立组，四个节点和六处标签保留，交叉处的路径可分别选取。 |
| 05 渐变扫光。横向光带与径向徽记单独运动 | 1.92 s / 355 | **通过。** 线性和径向渐变都保留为原生 SVG 定义，各自的绘制组可独立提取。色标动画可在矢量编辑阶段制作。 |
| 06 玻璃卡叠加。三卡移位后仍能透出新背景 | 2.42 s / 492 | **未达标。** 保留局部 `fill-opacity`，但画板内容区被填白，部分交叠颜色固化为单独路径。拖动卡片会破坏原来的透叠。 |
| 07 线条写入。逐根揭示细曲线并保留折线 | 4.96 s / 1,186 | **未达标。** SVG 有描边，原底稿的外弧和七条内弧未被忠实拆成独立曲线。若按生成路径做写入，笔顺和线条数量会改变。 |
| 08 粒子格。保留两处缺位，中央圆与其余粒子独立脉冲 | 3.46 s / 771 | **部分通过。** 42 个菱形使用 `use` 复用，两处空位和中央圆保留。圆作为图案父组的子组，工作台拒绝同时选择父子两层。需要在 SVG 中调整层级。 |
| 09 关节角色。肢体分段摆动，球单独运动 | 4.04 s / 943 | **部分通过。** 角色、球和关节标记能拆出，左右手臂与左右腿各在共享组内，并以整条肢体轮廓表示。绑定关节前还需拆开上臂、前臂等部件。 |
| 10 城市视差。按景深分层，并让五组车灯渐显 | 10.75 s / 2,698 | **通过。** 输出有 24 个具名组、6 个 `pattern` 和路牌文字 `STAGE 07`。楼群、道路、光轨可拆，试拍验证了三层小幅水平位移和五组光轨渐显。视差大幅拉开时需要补绘遮挡区。 |

[第 06、07 题修复报告与两段对照](repairs/README.md)使用原底稿重建独立透明卡片与中心线。上表保留原模型的验收结论。

## 三镜头动效验证

![徽标入场、数据揭示与城市视差的并排动效](results/motion-preview.webp)

试拍以工作台栅格器生成透明画片，以其关键帧采样器计算不透明度，及水平位移，再离线合成 36 个采样帧。WebP 可合并相同的静止帧。城市镜头包含小幅视差和车灯渐显。三个镜头的终帧与整幅 SVG 对比，RGB 最大通道差为 2/255。本轮有 9 题通过指定目标组的工作台画片检查。第 08 题的父子组冲突有独立记录。

- [逐题 PNG、SVG 和统计](results/)
- [目标组画片检查](results/workbench-checks.json)
- [关键帧与合成差异](results/motion-checks.json)

## 复跑

先按仓库[快速开始](../../README.md#quick-start)准备环境和原始权重。从仓库根目录执行。十张参考 PNG 已提交，可直接复测。需要重建原图时，运行 `.venv/bin/python acceptance/svg-capabilities/make_inputs.py`，其中中文样本使用系统黑体。

```sh
OUT=$(mktemp -d "${TMPDIR:-/tmp}/mlx-svg-mg.XXXXXX")
HF_HUB_OFFLINE=1 /usr/bin/sandbox-exec -p '(version 1)(allow default)(deny network*)' \
  .venv/bin/python acceptance/bench.py --runs 1 --output "$OUT" acceptance/svg-capabilities/inputs/*.png
.venv/bin/python acceptance/svg-capabilities/inspect_run.py "$OUT" --output "$OUT/review"
```

工作台画片检查与样片合成需要本机 MultiplaneStudio 和其已安装依赖。已提交的结果可直接查看。下面的命令复核已发布的 SVG。

```sh
node acceptance/svg-capabilities/check_workbench.mjs "$STUDIO_DIR" "$OUT/plates"
.venv/bin/python acceptance/svg-capabilities/make_motion.py "$OUT/plates" "$OUT/review"
```
