# parity/

> L2 | Parent: ../AGENTS.md

- `probe_cpu.py` 以官方模型建立 CPU 视觉与语言对照，输出逐位置证据。
- `probe_mlx.py` 调用生产 MLX 模型，校对固定前缀和 KV 缓存。
- `protocol.py` 规定两端共用的检查位置、分块大小和证据写入方式。
- `verify_injection.py` 从 CPU 视觉向量独立重放首步 logits，并绑定来源摘要。
- `diagnose_mlx.py` 注入 CPU 中间张量，跨越两处 KV 缓存扩容边界。
- `compare.py` 验证两端的图像与 token，再报告误差。
- `attention_control.py` 固定 CPU 的 Q/K/V 和 MLP 输入，对比两种注意力数值路径。
- `layer_control.py` 固定第八个语言层的 CPU 输入，区分注意力和 MLP 的误差。
- `gap_layers.py` 用同一视觉前缀比较语言隐藏态、MoE 路由及无缓存坐标预测。
- `short_cases.py` 从短样本独立生成结果核对文字和颜色。
- `short-cases.md` 保存标志与中文图表的 CPU 与 MLX 结果。
- `requirements-cpu.txt` 固定 CPU 参照环境依赖。
- `README.md` 记录输入、环境、复跑命令和证据边界。
- `comparison.json` 和 `report.md` 保存同一次完整计算的汇总。
- `evidence/` 保留张量、逐位置排名、输入摘要及运行日志。

[PROTOCOL]: Update this header on change, then check AGENTS.md
