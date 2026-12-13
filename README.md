# CodeReason-RL

**[DAPO 代码推理训练与验证](grpo/DAPO.md)** · 在旧 SFT 上使用非对称裁剪、动态补采、Token 级损失和超长软惩罚。已完成 CPU 机制验证，尚无该配置的 4B 模型评测结果。

已在 AutoDL 单张 RTX 4090 上完成 Qwen3-4B-Base 的 CodeAlpaca-3K FP16 QLoRA SFT：2 epochs、366 步，最佳 checkpoint 为第 350 步，验证 loss 为 0.349323。已归档训练和 Base/SFT 初步对照结果，详见 [本轮 SFT 工作说明](docs/02SFT训练与验证.md) 与 [实验索引](reports/experiments/sft4090-20261202/README.md)。SFT 运行说明见 [sft/SETUP.md](sft/SETUP.md)，后续 GRPO 结果见下方。

RLVR 已完成 MBPP 题库整理、本地 Docker 判题与 Binary/Dense 奖励实现；342 道训练题、87 道验证题的参考解通过全部 1,287 项原始测试。正式题库位于 `data/processed/MBPP-GRPO-Verified/`，详见 [判题系统与奖励](docs/04判题系统与奖励.md)。已完成 Dense GRPO 300 步：SFT 验证为 51/87，选出的最佳第 50 步权重为 52/87。该验证子集用于选 checkpoint，不是最终测试成绩；详见 [训练记录](docs/05GRPO训练与验证.md) 与 [实验归档](reports/experiments/grpo4090-20261202/README.md)。

Stage 2 云端入口集中在独立的 [`grpo/`](grpo/README.md)：合并 SFT、环境/沙盒验收、Base/SFT 验证基线、GRPO mock/smoke/pilot/full、保存恢复与 Binary/Dense 对照。4090 上的合并、SFT 功能基线和 Dense 真实训练已完成；Binary 对照及最终独立测试待完成。`sft/` 保持原阶段代码与产物。

代码推理模型后训练项目。当前已完成原始数据下载、CodeAlpaca-20k Case 1–5 数据清洗、LLM 评审、独立测试生成与 Docker 沙盒复核，以及 KodCode 合并拆分和独立 3K 小规模数据拆分。SFT 训练与初步验证已完成。

## 目录

- `docs/`：项目记录、阶段交接与参考计划；参考计划不代表全部已实施。
- `configs/`：数据审查与判题配置。
- `data/raw/`：固定 revision 的原始数据及上游说明文件。
- `data/manifests/`：来源、revision、大小、SHA256 与数据核验记录。
- `data/processed/`、`data/reports/`：后续处理结果和报告。
- `scripts/`：数据整理、环境验收与参考解验证脚本；`src/codereason/`、`tests/`：RLVR 判题、奖励和回归检查。
- `llm_judge/`：LLM 评审、只根据题目生成测试、隔离执行、预期复核与回归测试。
- `sandbox_service/`：隔离执行运行说明；远程服务适配待实现。
- `models/`、`outputs/`：后续模型与实验产物。
- `reports/figures/`、`reports/tables/`：后续实验报告。

CodeAlpaca-20k 每个 Case 只保留一份 JSON：Python 语言筛选后 9,019 条，Case 2 代码生成任务筛选后 8,189 条，Case 3 格式清洗后 8,189 条，Case 4 语法筛选后 7,937 条，Case 5 当前保留 7,646 条。文件位于 `data/processed/CodeAlpaca-20k/`；来源 revision 见 `data/manifests/CodeAlpaca-20k.source.json`，各文件条数、SHA256 和审查范围见 `data/manifests/code_alpaca_20k.cleaning.json`。原始数据与上游说明保留在本地 `data/raw/`。

Case 5 最近一轮从 7,809 条中排除 163 条，其中 41 条此前被 Judge 判为 PASS。最终测试方案覆盖 16,286 项测试。当前 7,646 条中，3,069 条通过现有执行测试，另有 4,577 条尚未充分验证；保留与测试通过均不代表所有输入下逻辑正确。

三份审查交付文件保存在 `outputs/llm_judge/`：`case5_test_passed.jsonl` 是 3,069 条通过当前测试的 Alpaca 数据；`case5_review_queue.jsonl` 是 4,577 条待核验索引，使用当前 Case 5 序号；`case5_strict_tests.jsonl` 是完整审计，包含测试、复核、删除原文和删除前序号。

当前小规模训练入口为 `data/processed/CodeAlpaca-3K/train.jsonl`（2,916 条）和 `test.jsonl`（153 条）。同目录 `all.jsonl` 是原始 3,069 条的逐字节副本，未再次筛除或改写答案。按相同题目及相同答案分组，以 seed 42 按约 95%/5% 拆分，组内记录不跨训练和测试集，拆分后的行顺序已打乱。条数、SHA256、原行号和检查范围见 `data/manifests/codealpaca_3k.split.json`；可用 `python scripts/prepare_codealpaca_3k.py` 重建。

较大规模数据位于 `data/processed/CodeAlpaca-KodCode/`：`train.jsonl` 462,800 条、`test.jsonl` 24,358 条；`provenance.jsonl` 记录来源及拆分映射，`exclusions.jsonl` 保留 8 条排除原文。该集合使用 CodeAlpaca 3,066 条及 KodCode 484,092 条，详见 `data/manifests/codealpaca_kodcode.merged.json`。小规模与大规模的拆分独立，不能用小规模测试集为已使用大规模训练集的模型提供独立评估。

经确认已删除冗余的完整 `merged.jsonl`、KodCode 三字段转换版及 19 个历史审查/断点/进度文件。原始 KodCode Parquet（含测试用例）、CodeAlpaca 原文、Case 1–5 各一份 JSON 和正式审计均保留。删除范围与执行记录见 `data/manifests/dataset_cleanup_plan.json`、`dataset_cleanup_execution.json`。如需重新合并，先运行 `python scripts/prepare_kodcode_v1.py` 从保留的原始文件恢复转换版，再运行 `python scripts/merge_codealpaca_kodcode.py`。

正式评审入口为 `python -m llm_judge pipeline --help`。API 配置模板为 `llm_judge/.env.example`，真实配置放在同目录 `.env`，隔离执行需要 Docker。可用 `python -m unittest llm_judge.test_judge llm_judge.test_strict_review -q` 运行工程测试。已应用的审计日志绑定筛选前数据哈希，下一轮修改同一个 Case JSON 时应指定新的 `--log` 路径。早期 `scripts/clean_code_alpaca_case5_logic.py` 会从 Case 4 重建并覆盖 Case 5，结果不包含后续 LLM 和人工复核。

MBPP full 的 train 用于后续 RLVR，validation 留作验证，test 留作最终评估；prompt 不用于训练。HumanEval 仅用于评估。CodeContests 为可选扩展，尚未进行 Python 题筛选。

详细下载与核验信息见 `data/manifests/`。SFT 与首轮 Dense GRPO 均已完成；本地已备份 SFT adapter、GRPO 最佳与最终权重、完整训练及验证日志，权重不提交 Git。首轮验证最佳 52/87，最终 51/87；改进训练题库与下一次云端操作见 [GRPO v2 指南](grpo/RUN_V2.md)。

## Git 同步约定

仓库：https://github.com/2chaochan/CodeReason-RL

代码、配置、文档、测试、CodeAlpaca 各 Case 和独立 3K 数据，以及 `data/manifests/`、`data/reports/` 中的来源和核验记录随 Git 更新。KodCode 转换版及大规模合并目录为本地大文件，已通过 `.gitignore` 排除。CodeAlpaca-20k 清洗不保留同一 Case 的多轮迭代数据集和说明文件。

`data/raw/` 原始数据、`models/` 模型权重、缓存和凭据不提交。`outputs/` 默认忽略，仅上述三份 Case 5 正式交付 JSONL 纳入 Git；已确认的历史临时评审、断点和调试日志已清理，新增运行日志默认忽略。后续各阶段的模型权重均保存在仓库外或被忽略的目录内。小型实验汇总表和图可放在 `reports/` 并提交。

在项目目录中同步后续改动：

```bash
git status
git add src scripts configs tests sandbox_service data/processed data/manifests data/reports docs reports README.md .gitignore
git diff --cached --stat
git commit -m "Describe the completed change"
git push origin main
```

提交清洗数据时，同时记录来源 revision、原始 task_id、清洗规则版本、seed、划分及剔除统计。保留上游许可与来源说明。单文件接近或超过 GitHub 普通 Git 的大小限制时，先采用合理分片或配置 Git LFS，并核对数据存储额度。
