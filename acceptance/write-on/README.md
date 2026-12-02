# 逐笔写入时间线

**English.** MultiplaneStudio can now adopt extracted centerlines as a write-on layer. Every stroke has a selectable timeline row, a reversible direction and editable start and end times. Both example projects were saved and reimported through the browser. Their videos were encoded from the built-in PNG sequence export.

## 使用

在「场景图层 → ＋ → 修复 MG 素材」选择线稿，选择「逐笔写入（中心线描边）」，生成后点「加入逐笔时间线」。选中逐笔图层，时间线会展开各笔。在时间线上点笔画名称或时间条，检查器会显示该笔的起笔端。

- 「前移一位／后移一位」把笔画放进另一时间段，保留已有时间段的分布。
- 「反转方向」从折线另一端开始写入。落笔位置由检查器中的圆点标明。
- 输入开始与结束秒数，点「应用起止时间」。时间段可交叠，列表按开始时间排序。
- 通过「导出 → 工程文件」保存 JSON。通过顶部工程名下的「导入工程」重新打开。

镜头内嵌中心线坐标和时间，不依赖原图、模型、修复任务目录或网络。导出画面和工作台在同一时间取相同的笔画长度。两段演示的文字与版式是独立图像层，背景是纯色层。

## 可编辑镜头

| 镜头 | 逐笔验收 | 产物 |
| --- | --- | --- |
| 指纹 | 9 笔。把第 2 笔移到首位，反向，设为 0.25–0.68 秒。0.33 秒的正反向导出相差 1,775 个像素。 | [工程 JSON](fingerprint/project.json) · [MP4](fingerprint/film.mp4) · [时间线截图](fingerprint/timeline.png) · [验收数据](fingerprint/checks.json) |
| 流程图 | 3 笔。把第 2 笔移到首位，反向，设为 0.16–0.96 秒。0.53 秒的正反向导出相差 3,004 个像素。 | [工程 JSON](workflow/project.json) · [MP4](workflow/film.mp4) · [时间线截图](workflow/timeline.png) · [验收数据](workflow/checks.json) |

两次均从上一轮的 Lucide PNG 重新提取，未导入原始矢量。通过 Chrome 实际点击采用、选择、重排、反向和修改时间。分别验证刷新读回 SQLite、导出 JSON 和重新导入。两个镜头均由工作台导出完整的 96 帧 PNG 序列，再编码为 960 × 540、24 fps、4 秒 H.264 MP4。逐帧检查通过，末尾画面稳定。工作台 37 项测试及生产构建通过，部署前后的主工程状态逐字节一致。[输入与许可](../field-mg/README.md)

![指纹终帧](fingerprint/still.jpg)
![流程图终帧](workflow/still.jpg)

## 补丁与复跑

在 MultiplaneStudio 根目录安装。若未安装第一阶段修复面板，先应用[素材修复补丁](../field-mg/multiplane-mg-repair.patch)。然后用 `git apply --check` 检查并应用[逐笔时间线补丁](multiplane-write-on.patch)。沿用已可运行的 `mlx_unlimited_svg.mg_repair`。旧描边候选需重新生成一次，以写入工程需要的中心线数据。

复跑脚本会自行启动独立回环服务和临时 SQLite，完成后关闭服务。先安装工作台的 npm 依赖。从本仓库根目录运行：

```bash
uv run --no-project --with playwright --with Pillow --with imageio-ffmpeg \
  python acceptance/write-on/verify_shots.py \
  --studio /absolute/path/to/MultiplaneStudio \
  --chrome '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' \
  --output runs/write-on-recheck
```

## Adversarial Review

- **形状与顺序。** 初始顺序取自静态线稿的几何位置。交叉处按静态骨架分段。闭环沿用提取时的起笔点，可反转推进方向。反向与重排不改写中心线坐标。
- **工程边界。** 采用阶段只读取已验证的数值折线。笔画越界或结束早于起笔时拒绝提交。预演和版本号保护当前镜头，采用前后的项目可用 JSON 独立归档。
- **可回放证据。** 每次导出检查帧连续性、分辨率、墨迹随时序增加和末尾稳定。反向检查比较同一时刻的两张实际导出 PNG。两份工程均可重新打开。按这些条件放行。
