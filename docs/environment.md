# 本地环境与复现

- 项目路径：`/Users/toph/Documents/Projects/minimind`。
- macOS 26.6，ARM64，Apple M5，CPU 10 核（4 Performance + 6 Efficiency），16 GB 统一内存。
- 初始磁盘可用约 318 GiB。Git 2.50.1（Apple Git-155），系统 Python 3.9.6。
- 项目独立 `.venv`：PyTorch 2.8.0、Transformers 4.57.6、NumPy 1.26.4；完整版本见 `requirements-local.lock.txt`。不安装 CUDA、Linux 训练依赖、付费 API 客户端或原仓库全部 requirements。
- MPS built=True；普通受限沙箱 available=False，允许访问 Metal 的执行环境 available=True。CPU 与 MPS 均已完成随机小模型前向和两份真实权重推理。MPS 重跑需在能访问 Metal 的终端执行。
- 初次 MPS 推理包含图/内核启动成本，权重验证计时仅用于 smoke，不是正式性能结论。正式 benchmark 另外预热并同步。
- Python 自带 LibreSSL 导致 urllib3 提示、matplotlib/pyparsing 有弃用提示；离线 tokenizer、权重加载和全部测试正常。此阶段未修改全局环境。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.lock.txt
.venv/bin/python -m pip check
MPLCONFIGDIR=/private/tmp/minimind-matplotlib .venv/bin/python -m pytest -q
```

`requirements.txt` 保持原样。`.gitignore` 忽略权重、恢复检查点、原始 Notebook/日志、大数据、虚拟环境、缓存和敏感文件；只提交自行构建的 200 条评测数据、统计结果及报告。

目录用途：`benchmarks/` 性能对照；`experiments/` 公共加载、固定配置、能力评估、结构和日志分析；`results/` 可审查的小型原始测量、逐样本输出和图；`docs/` 报告；`tests/` 正确性测试；`weights/` 指向原始权重的本地软链接；`logs/` 预留本地运行日志。原 `scripts/`、`dataset/`、`trainer/`、`model/` 继续承担原用途。
