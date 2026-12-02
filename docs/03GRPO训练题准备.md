# GRPO 训练题静态整理

日期：2026-12-02。本阶段整理 MBPP full 的训练题、验证题、函数接口和原始测试，供后续隔离判题和 GRPO 使用。未执行任何数据集代码，尚不能作为已通过参考解验证的正式训练集。

后续进展：同日已完成独立 Docker 参考解验证，342 道训练题、87 道验证题的 1,287 项原始测试全部通过；正式已验证版本位于 `data/processed/MBPP-GRPO-Verified/`。本文件保留静态整理阶段的原始状态，当前判题与奖励记录见 [04判题系统与奖励](04判题系统与奖励.md)。

## 结果与文件

| 用途 | 原始题数 | 静态整理后 | 原始测试数 | 文件 |
|---|---:|---:|---:|---|
| GRPO 训练候选 | 374 | 342 | 1,026 | `data/processed/MBPP-GRPO/train.jsonl` |
| RL 验证候选 | 90 | 87 | 261 | `data/processed/MBPP-GRPO/validation.jsonl` |
| 排除记录 | — | 35 | — | `data/processed/MBPP-GRPO/exclusions.jsonl` |

训练题排除 32 道：30 道涉及跨集重合、SFT 重合或训练集内部重复，2 道需要自定义类及输入构造适配（task_id 601、927）。验证题排除 3 道：516、538、584 与最终测试题存在任务或代码结构重合。这里的排除包含保守的结构重合策略，不宣称每对都已证明语义等价。

原始 split 不重分、不混合，保留源文件顺序；采样 seed 由后续 Trainer 控制。所有排除题都保留原文和原因，没有改写参考答案或测试。342/87 是执行验证前的规模，后续参考解失败或判题协议无法适配时可能减少。

MBPP test 500 题和 HumanEval 164 题只用于本次静态污染排查，未导出到训练目录、未运行测试。MBPP prompt 10 题不训练；sanitized 与 full 不混合。后续验证结果应明确标注实际使用的 87 题子集，不能直接写成完整 MBPP validation 90 题的成绩。

## 来源与重复排查

- MBPP：`google-research-datasets/mbpp`，full，revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`，CC-BY-4.0；原始数据卡保留于 `data/raw/mbpp/README.md`。
- HumanEval：固定 revision `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`，只参与重合排查。
- SFT：核查实际使用的 CodeAlpaca-3K train 2,916 条和参与 checkpoint 选择的 test 153 条；未把尚未用于训练的 KodCode 大集合算作模型已见数据。
- 每次重建核对来源 manifest 的 revision、文件大小与 SHA256；SFT 两份文件额外固定哈希。

排查规则：

1. 规范化题干完全相同，或忽略格式与顶层函数名后的 AST 完全相同，保守排除候选侧；AST 保留变量名、常量、运算符和顺序。训练内部优先保留原始行号较早的题。
2. 词集合 Jaccard ≥0.7 且字符 SequenceMatcher ≥0.9 的题对进入逐项审查。未审查的近似匹配默认隔离，不自动放行。
3. 本轮共记录 173 对：24 对精确/结构命中、15 对近似审查后排除、134 对不同任务。题对数会重复涉及同一道题，不能相加当作排除题数。
4. 奇数/偶数、最大/最小、第一项/最后一项等明确改变任务的题对保留；同一任务换措辞或同一排序操作换算法保守排除。SFT 中的普通列表首次位置查找与 MBPP 的有序数组版本也保守排除。

完整证据在 `data/reports/mbpp_grpo_overlap_audit.jsonl`；近似题的决定在 `configs/mbpp_grpo_overlap_review.json`，每项绑定两侧题干及代码指纹。来源改变时旧审查不能静默复用。这些启发式与描述审查不保证消除了所有语义近重复，更不能证明预训练无污染。

## 单题格式与信息边界

每行保留：

- `task_id`、原始 `source_task_id`、split、revision、源文件与行号、源记录哈希。
- `text`、`entry_point`、`signature`、`prompt_version`、`prompt`、`prompt_tokens`。
- 原文 `reference_code`、`tests`、`test_setup_code`、`challenge_tests`，以及静态读取的 `reference_imports`。
- `reference_validation="not_run"`、`ready_for_training=false`。

函数名由参考代码定义与原始测试调用交叉识别；不凭题干猜测。prompt 使用与 SFT 相近的 `### Problem / ### Answer` 文本风格，增加 `### Interface` 及只输出完整 Python 代码的要求。只把题意和函数接口传给生成模型，不能把整条记录自动套进聊天模板；测试、参考答案和 setup 均属于判题侧元数据。签名不含参考函数体。

奖励测试固定为原始 `test_list`，每题 3 项；训练、验证源记录的 `challenge_test_list` 均为空。预留字段不代表新增或扩充了测试。Binary 与 Dense 后续必须使用完全相同的测试库。

使用已保存 SFT tokenizer 的 `tokenizer.json` 离线计数，`add_special_tokens=false`，不套 chat template，不截断题目。原始训练题 prompt 最长 105 tokens，验证题最长 87 tokens；512 tokens 上限下没有长度排除。tokenizer SHA256 和 tokenizers 版本见 manifest；若 RL 改用其他模板或 tokenizer，需要重新检查。

## 重建与检查

本地已安装 pyarrow 23.0.0、tokenizers 0.22.2；脚本不下载数据或模型。先按来源清单准备本地原始数据，再运行：

```bash
python scripts/prepare_mbpp_grpo.py --tokenizer-json models/adapters/sft4090-20261202/tokenizer.json
python -m unittest discover -s tests -p test_prepare_mbpp_grpo.py -v
```

未传 tokenizer 时仍可完成静态处理，但 `prompt_tokens` 为 null，manifest 明确记录未检查长度。默认近似审查文件为 `configs/mbpp_grpo_overlap_review.json`。缺失审查文件会保守隔离近似题，不能把这样的导出与本轮 342/87 题版本混为同一个数据版本。

来源、策略、脚本和审查文件哈希、逐输出哈希、题数、排除原因及长度报告位于 `data/manifests/mbpp_grpo.prepared.json`。本轮通过 11 项回归检查，并独立逐条核对所有导出题的参考解、测试、setup、原始行号、split 与原文件一致；确认保留题无尚未处理的命中。

## 下一步：隔离参考解验证

本地 Docker CLI 可用，但本次检查时 Docker Linux 后端未运行，因此没有执行参考代码或测试。这里不把静态语法通过当成功能通过。

下一阶段建立隔离判题协议后，先验证这些候选题的参考解在全部原始测试下通过，区分基础设施故障与题目/参考解失败，保存逐题证据，再导出正式可训练版本并固定其哈希。原始测试不能直接与候选代码拼成一个可自报通过数的脚本；自定义类题也要等可信输入适配完成后再考虑恢复。

完成这一步后，才用同一评测协议建立 SFT 功能基线，接入真实 GRPO 奖励。当前未开始训练或功能评测。
