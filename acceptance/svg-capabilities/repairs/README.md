# 两个 MG 难例的修复 · MG repair studies

保留原测试 PNG 和 BF16 输出。使用同一份底稿的几何与色值重建可编辑 SVG，再用同一时间线制作左右对照。每段时长 4 秒，按 16 fps 采样 64 帧。WebP 会合并相同的静止帧。模型仍使用百度原版预处理和权重。这里交付两项经验证的矢量后处理。

**English.** Two original MG fixtures were repaired from their source geometry. The glass cards regain independent opacity and live compositing. The write-on scene regains eight open arcs, a separate accent trace and seventeen independently animated ticks. Both clips use the same timeline for the model and repaired versions.

## 06 玻璃卡片叠加

![玻璃卡片修复前后。分离时原版留有旧交叠片，修复版保持透明叠加](artifacts/06-glass-card-overlap/motion.webp)

### 问题定位

百度的图像预处理在编码前先把 RGBA 合成到白底。视觉编码器收到的是合成后的 RGB。同一个合成色可由不同颜色与 alpha 产生，重叠区域也可能对应多种原始图层组合。模型输出进一步把白底、两张已经变浅的卡片和旧交叠区分别画成路径。虽然两个路径还带有 `fill-opacity`，画板内容区的白色路径仍让合成输出变为不透明。移动卡片后，独立的 `overlapping-panels` 路径留在原位置。[预处理实现](../../../mlx_unlimited_svg/preprocess.py) · [原模型 SVG](../results/06-glass-card-overlap/output.svg)

### 落地修复

1. 保存原始 RGBA 和对象顺序。能从设计稿取得卡片尺寸、圆角、底色和 alpha 时，逐个迁移到 SVG。
2. 将三张卡片恢复为独立的 `rect` 和原有 `fill-opacity`，按背卡、前卡、竖带绘制。白环作为竖带的子元素。移除白底和固化的交叠片。
3. 给前卡和竖带加位置关键帧，交叠色由 SVG 按新位置合成。换深色和浅色底检查边缘与透叠。若只有一张合成图，用原始设计稿或人工拆层确认被遮形状和 alpha。

本次用原底稿中三个圆角矩形的定义完成重建。固定画板的五个采样点上，原图与修复 SVG 的 alpha 均为 **0、126、153、185、116**，模型输出对应五点均为 **255**。第 2 秒卡片分离，测试点由原版的 **255** 恢复到修复版的 **116**。白环随竖带移位，旧位置只剩卡片透叠色。动效首尾回到同一画面。[三列静态对照](artifacts/06-glass-card-overlap/comparison.jpg) · [修复 SVG](artifacts/06-glass-card-overlap/repaired.svg) · [像素证据](artifacts/06-glass-card-overlap/checks.json)

## 07 逐笔写入

![逐笔写入修复前后。原版路径回走，修复版按独立开放曲线推进](artifacts/07-stroke-write-on/motion.webp)

### 问题定位

模型保留了 `stroke`，但把原图的 **1 条外弧和 7 条内弧**重绘为 **3 条闭合、局部反向重复的路径**。珊瑚色折线被改成深色闭合路径，回走一遍已有折线。17 根刻度合并为一个填充路径。逐笔动画依靠路径的方向和长度计算显示区间，这些结构会让笔尖倒走、跨线或让整排刻度同时出现。[原模型 SVG](../results/07-stroke-write-on/output.svg)

### 落地修复

1. 保留模型可用的构图参考，把需要写入的线条重建为单向、开放的中心线路径。每个笔画给独立 ID。若有设计源，优先迁移中心线与笔画顺序。只有栅格图时，可先提取细线骨架、拟合圆弧或 Bézier，再手工核对分叉和端点。
2. 本例用原底稿的椭圆边界、角度和宽度重建 8 条开放弧线，另建 1 条珊瑚色折线和 17 根独立刻度。按外弧、内弧、折线、刻度的次序，用线长驱动 `stroke-dasharray` 和 `stroke-dashoffset`。
3. 用 SVG 渲染器预烘焙帧，或在带原生路径动画的工具中制作逐笔效果。MultiplaneStudio 当前导入分组会栅格化为画片，适合管理合成与镜头。逐笔路径应在进入画片前设置或渲染。

在统一画板内，按横纵各 2 像素的 5 × 5 邻域检查墨迹。**原图墨迹找到对应线条的比例从 67.19% 提升到 100%**，生成图墨迹能在原图找到对应的比例从 **73.89% 提升到 100%**。这个指标衡量本样本的线条位置，颜色和方向由独立路径及动效检查确认。修复版首帧无墨迹，写入过程覆盖逐步增加，终帧与修复 SVG 静态渲染逐像素一致。[三列静态对照](artifacts/07-stroke-write-on/comparison.jpg) · [修复 SVG](artifacts/07-stroke-write-on/repaired.svg) · [路径与帧检查](artifacts/07-stroke-write-on/checks.json)

## 复跑

从仓库根目录运行。脚本读取已提交的原 PNG 和 BF16 输出，使用 Pillow、NumPy 与 macOS 的 `sips` 重建并渲染，不需要重新下载或调用模型。输出目录需尚未存在。

```sh
OUT=$(mktemp -d "${TMPDIR:-/tmp}/mlx-mg-repairs.XXXXXX")
/usr/bin/sandbox-exec -p '(version 1)(allow default)(deny network*)' \
  .venv/bin/python acceptance/svg-capabilities/repairs/build.py --output "$OUT/artifacts"
printf '%s\n' "$OUT/artifacts"
```

## Adversarial Review

- **透明度恢复**依赖独立对象的原始参数。合白后的 RGB 缺少可唯一反推的图层信息，先确认来源再交付可移动画片。
- **逐笔写入**要求中心线、方向、端点和笔画 ID 正确。仅校验 XML 或 `stroke` 属性会放过回走和误连。检查中间帧及最终渲染。
- **复核证据**保留模型输出和原图的 SHA-256，并分别保存修复 SVG 与对照。验收范围为这两张固定底稿的矢量重建和四秒动效。
