# Task08复现与验收

仅推理与审计，所有命令均不训练。使用已有.venv；需要真实本地权重软链接、requirements-task08.lock.txt。输出目录已冻结，重跑同配置会断点补缺；修改代码或配置需改输出目录，禁止清空历史结果。生成器identity包含权重/输入/Tokenization/源码hash，配置不一致拒绝混跑。采样每题固定seed（17/42/808），非挑选最优回答。源码未进入trainer主路径。

```bash
.venv/bin/python -m pip install -r requirements-task08.lock.txt
.venv/bin/python -m pytest -q --junitxml=results/phase2/tests.xml
.venv/bin/python -m pip check
# 已冻结v2：勿重建覆盖；只在干净副本未有eval_v2时运行
# .venv/bin/python -m experiments.task08.build_v2
.venv/bin/python -m experiments.task08.badcase
.venv/bin/python -m experiments.task08.inference --stage dev
# 唯一组合配置详见selection.json；复跑使用inference.run同一组合
# selection.json在dev后冻结，禁止再根据历史test或v2调整
.venv/bin/python -m experiments.task08.inference --stage final
.venv/bin/python -m experiments.task08.inference --stage v2
.venv/bin/python -m experiments.task08.inference --stage pretrain
.venv/bin/python -m experiments.task08.probability
# 下载固定公开版本16个1.5MiB分散窗口，原始语料保持ignored
.venv/bin/python -m experiments.task08.fetch_data
HF_HOME="$PWD/.cache/huggingface" .venv/bin/python -m experiments.task08.audit
.venv/bin/python -m experiments.task08.supplement
.venv/bin/python -m experiments.task08.mask_candidate
.venv/bin/python -m experiments.task08.candidate_corpus
MPLCONFIGDIR=/private/tmp/minimind-matplotlib .venv/bin/python -m experiments.task08.summarize
.venv/bin/python -m experiments.task08.write_reports
.venv/bin/python -m experiments.task08.validate
```

CSV文本字段用JSON转义显示换行和空白，完整原文在JSONL中。

原始constructor32验证、设备probe及开放问答补充的确切命令保存在experiments/task08/probes.py；唯一组合也可由该模块重跑。v2保留集没有运行入口；勿修改guard。未来训练数据不得含v1/v2题目答案或保留模板族直接变体。

新增主要文件：scoring.py独立指标；build_v2.py与v2_manifest.json冻结集；inference.py生成/续跑；protocol.md/selection.json冻结协议和决策；badcase.py与manual_reviews.json分类依据；probability.py概率诊断；fetch_data.py/audit.py/supplement.py真实语料审计；mask_candidate.py/candidate_corpus.py候选及监督差异；summarize.py/write_reports.py报表；validate.py验证交付。原始语料/权重/下载头/缓存均不提交。

CSV导出使用LF行结束，不修改原始输出字符。开发过程中语料审计因参考边界与序列化校验多次重跑，最终单次时长单独记录；未精确计量总CPU耗时，不能把一次审计时长当全部任务总成本。相关修正见engineering_notes.json。
