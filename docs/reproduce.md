# 第一阶段复现入口

在项目根目录执行，仅推理/统计，不含任何训练命令。系统要求与版本见 environment.md。权重不上传，先将自己的原始文件放到 `minimind_assets/weights/`；或者将 CLI `--weight` 改为实际文件。`verify_assets` 还依赖原始日志、Notebook和SFT resume，纯推理脚本不依赖它们。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.lock.txt
export MPLCONFIGDIR=/private/tmp/minimind-matplotlib
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q

# 原始权重与CPU/MPS smoke（会生成验证报告，先备份已有输出）
.venv/bin/python -m experiments.verify_assets

# 结构统计与真实cache；日志分析
.venv/bin/python -m experiments.gqa_analysis
.venv/bin/python -m experiments.inspect_real_cache
.venv/bin/python -m experiments.analyze_logs

# Benchmark 拒绝覆盖已存在目录，复跑换新目录名
.venv/bin/python -m benchmarks.kv_cache \
  --weight minimind_assets/weights/full_sft_t4_seq512_768.pth \
  --device mps --output results/kv_mps_rerun

# 冻结集由Git直接提供；build_dataset会拒绝覆盖已存在数据
# 两模型的A协议（各自正常模板）
.venv/bin/python -m experiments.evaluate \
  --weight minimind_assets/weights/pretrain_768.pth --kind pretrain \
  --device cpu --protocol A --split test --output results/rerun_A_pretrain
.venv/bin/python -m experiments.evaluate \
  --weight minimind_assets/weights/full_sft_t4_seq512_768.pth --kind sft \
  --device cpu --protocol A --split test --output results/rerun_A_sft
.venv/bin/python -m experiments.compare_models \
  --pretrain results/rerun_A_pretrain --sft results/rerun_A_sft \
  --output results/rerun_comparison_A

# 协议B：两模型同一文本/同一token，自动使用固定18条ID
.venv/bin/python -m experiments.evaluate \
  --weight minimind_assets/weights/pretrain_768.pth --kind pretrain \
  --device cpu --protocol B --split test --output results/rerun_B_pretrain
.venv/bin/python -m experiments.evaluate \
  --weight minimind_assets/weights/full_sft_t4_seq512_768.pth --kind sft \
  --device cpu --protocol B --split test --output results/rerun_B_sft
.venv/bin/python -m experiments.compare_models \
  --pretrain results/rerun_B_pretrain --sft results/rerun_B_sft \
  --output results/rerun_comparison_B
```

开发集试运行给 evaluate 增加 `--split dev --pilot`，每类1条，共6条；不要用测试集调试。断点续评直接重跑同一命令、同一输出目录，manifest哈希不一致时会拒绝；需要新协议或新权重时用新目录。比较器也拒绝覆盖已有目录。

可指定 `--model-config`、`--generation-config`、`--dataset`、`--dataset-manifest`。当前执行器只支持已定义的贪心设置，拒绝传入尚未实现的采样配置。自建新数据/规则应新增版本及固定哈希，不能改v1迎合模型输出。

单元测试包含数据冻结、读入校验、严格答案/JSON评分、echo豁免、重复/异常、分类分母、cache logits与原始generate一致性、模板差异、断点续评仅补缺项与防混跑。没有原仓库tests目录可额外运行；原始接口由新增测试交叉验证，不训练。

Git交付：当前本地HTTPS凭据未配置，push返回 `could not read Username`。配置Mac的GitHub凭据后执行 `git push -u origin resume-optimization`；不要强推或合并master。
