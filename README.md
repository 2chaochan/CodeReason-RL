# CodeReason-RL

已在 AutoDL 单张 RTX 4090 上完成 Qwen3-4B-Base 的 CodeAlpaca-3K FP16 QLoRA SFT：2 epochs、366 步，最佳 checkpoint 为第 350 步，验证 loss 为 0.349323。已归档训练和 Base/SFT 初步对照结果，详见 [本轮 SFT 工作说明](docs/02SFT训练与验证.md) 与 [实验索引](reports/experiments/sft4090-20261202/README.md)。独立功能评测与 RL 尚未执行；运行说明见 [sft/SETUP.md](sft/SETUP.md)。

代码推理模型后训练项目。当前已完成原始数据下载、CodeAlpaca-20k Case 1–5 数据清洗，以及 LLM 评审、独立测试生成和 Docker 沙盒复核。SFT 训练与初步验证已完成，RLVR 尚未启动。

## 目录

- `docs/`：附件工作流参考，不代表已实施或全部采纳。
- `configs/`：后续配置。
- `data/raw/`：固定 revision 的原始数据及上游说明文件。
- `data/manifests/`：来源、revision、大小、SHA256 与数据核验记录。
- `data/processed/`、`data/reports/`：后续处理结果和报告。
- `scripts/`：数据清洗脚本；`src/codereason/`、`tests/`：预留目录。
- `llm_judge/`：LLM 评审、只根据题目生成测试、隔离执行、预期复核与回归测试。
- `sandbox_service/`：后续隔离执行服务。
- `models/`、`outputs/`：后续模型与实验产物。
- `reports/figures/`、`reports/tables/`：后续实验报告。

CodeAlpaca-20k 每个 Case 只保留一份 JSON：Python 语言筛选后 9,019 条，Case 2 代码生成任务筛选后 8,189 条，Case 3 格式清洗后 8,189 条，Case 4 语法筛选后 7,937 条，Case 5 当前保留 7,646 条。文件位于 `data/processed/CodeAlpaca-20k/`；来源 revision 见 `data/manifests/CodeAlpaca-20k.source.json`，各文件条数、SHA256 和审查范围见 `data/manifests/code_alpaca_20k.cleaning.json`。原始数据与上游说明保留在本地 `data/raw/`。

Case 5 最近一轮从 7,809 条中排除 163 条，其中 41 条此前被 Judge 判为 PASS。最终测试方案覆盖 16,286 项测试。当前 7,646 条中，3,069 条通过现有执行测试，另有 4,577 条尚未充分验证；保留与测试通过均不代表所有输入下逻辑正确。

三份审查交付文件保存在 `outputs/llm_judge/`：`case5_test_passed.jsonl` 是 3,069 条通过当前测试的 Alpaca 数据；`case5_review_queue.jsonl` 是 4,577 条待核验索引，使用当前 Case 5 序号；`case5_strict_tests.jsonl` 是完整审计，包含测试、复核、删除原文和删除前序号。

当前小规模训练入口为 `data/processed/CodeAlpaca-3K/train.jsonl`（2,916 条）和 `test.jsonl`（153 条）。同目录 `all.jsonl` 是原始 3,069 条的逐字节副本，未再次筛除或改写答案。按相同题目及相同答案分组，以 seed 42 按约 95%/5% 拆分，组内记录不跨训练和测试集，拆分后的行顺序已打乱。条数、SHA256、原行号和检查范围见 `data/manifests/codealpaca_3k.split.json`；可用 `python scripts/prepare_codealpaca_3k.py` 重建。

正式评审入口为 `python -m llm_judge pipeline --help`。API 配置模板为 `llm_judge/.env.example`，真实配置放在同目录 `.env`，隔离执行需要 Docker。可用 `python -m unittest llm_judge.test_judge llm_judge.test_strict_review -q` 运行工程测试。已应用的审计日志绑定筛选前数据哈希，下一轮修改同一个 Case JSON 时应指定新的 `--log` 路径。早期 `scripts/clean_code_alpaca_case5_logic.py` 会从 Case 4 重建并覆盖 Case 5，结果不包含后续 LLM 和人工复核。

MBPP full 的 train 用于后续 RLVR，validation 留作验证，test 留作最终评估；prompt 不用于训练。HumanEval 仅用于评估。CodeContests 为可选扩展，尚未进行 Python 题筛选。

详细下载与核验信息见 `data/manifests/`。当前未下载模型、未安装训练依赖、未启动训练。

## Git 同步约定

仓库：https://github.com/2chaochan/CodeReason-RL

代码、配置、文档、测试、`data/processed/` 中的清洗数据，以及 `data/manifests/`、`data/reports/` 中的来源和核验记录随 Git 更新。CodeAlpaca-20k 清洗不保留迭代数据集和多轮说明文件。

`data/raw/` 原始数据、`models/` 模型权重、缓存和凭据不提交。`outputs/` 默认忽略，仅上述三份 Case 5 正式交付 JSONL 纳入 Git；临时评审、断点文件和调试日志保留在本地。后续各阶段的模型权重均保存在仓库外或被忽略的目录内。小型实验汇总表和图可放在 `reports/` 并提交。

在项目目录中同步后续改动：

```bash
git status
git add src scripts configs tests sandbox_service data/processed data/manifests data/reports docs reports README.md .gitignore
git diff --cached --stat
git commit -m "Describe the completed change"
git push origin main
```

提交清洗数据时，同时记录来源 revision、原始 task_id、清洗规则版本、seed、划分及剔除统计。保留上游许可与来源说明。单文件接近或超过 GitHub 普通 Git 的大小限制时，先采用合理分片或配置 Git LFS，并核对数据存储额度。
