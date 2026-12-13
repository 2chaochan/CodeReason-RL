# 在 Qwen3-4B 代码生成任务上复现 DAPO

依据 [Yu 等，DAPO，算法 1 和第 3 节](https://arxiv.org/abs/2503.14476) 实现四项核心机制。项目使用旧 SFT、LoRA 和 SandboxFusion 隐藏测试，将论文的数学答案判定替换为 Python 代码执行。这里验证算法实现，尚未验证 4B 模型的泛化收益。

## 训练时改变了什么

| 问题 | 实现 | 验证办法 |
|---|---|---|
| 原单次更新的概率比恒为 1，无法检验裁剪 | **Clip-Higher**。每批第一次前向缓存旧策略对实际生成 Token 的对数概率，所有候选反向完成后才更新参数。第二次前向沿用固定分母。概率比裁剪区间为 [0.80, 1.28] | 查看每轮的概率比范围以及按优势符号统计的上下界裁剪次数 |
| 全对和全错的组不能区分候选优劣 | **动态采样**。每题生成 8 个答案，仅接受隐藏测试全过数为 1–7 的题。在同一策略下无放回补齐 16 组，题池不足时中止当前批 | 同时记录所有尝试题、全对组、全错组、入选题和采样 Token 成本 |
| 逐条取平均会让长短答案中每个 Token 的权重不同 | **Token 级损失**。逐候选累积梯度，分母固定为整批有效回答的 Token 总数。排除提示和补齐部分，保留实际生成的终止 Token | 长度为 1 和 3 的合成样本验证分母，序列平均会产生不同梯度 |
| 靠近输出上限时容易截断 | **超长软惩罚**。按实际回答长度计，448 以内不扣分，480 扣 0.5，512 扣 1。二值正确性先映射到 ±1，再叠加惩罚，每题独立标准化 | 原始通过率单独记录，长度不参与筛选和正式评测 |

对每个有效 Token，令 `r = exp(logp_new - logp_old)`，`A` 为对应回答的组内标准化优势。最小化
`-sum(min(r*A, clamp(r, 0.8, 1.28)*A)) / N`，其中 N 是整批回答 Token 数。KL 系数为 0。正优势只统计上界裁剪，负优势只统计下界裁剪。

## 运行

沿用 [训练环境与沙盒准备](KODCODE_TRAINING.md)。需可访问已安装 pytest 的 SandboxFusion，代码仅在沙盒内执行。仓库随附冻结题池，训练时无需再构建。以下命令在项目根目录执行。

```bash
python -m grpo.kodcode_train \
  --model /private/CodeReason-migration/models/Qwen3-4B-SFT-GRPO \
  --dapo-config grpo/configs/kodcode-dapo.json \
  --sandboxfusion-url http://127.0.0.1:18081 \
  --output /private/outputs/kodcode-dapo-v1
```

默认使用 [KodCode 配置](configs/kodcode16.json) 和 [DAPO 参数](configs/kodcode-dapo.json)，学习率 1e-5。训练温度 0.8，top_p=1，top_k=0，使概率比对应温度缩放后的完整分布。评估保持冻结协议的 top_p=0.95。省略 DAPO 参数和动态采样参数即可沿用原始 GRPO 入口。

题池来自 [KodCode-Light-RL-10K 的已筛选版本及许可说明](KODCODE_POOL.md)，沿用 CC BY-NC 4.0。通过 [示例转换](../scripts/prepare_kodcode_ab.py) 和 [题池扩展](../scripts/prepare_dynamic.py) 生成 A 组 800 题及额外 1,800 题，另留 200 题监测。训练题每题最多采样一组，同一组候选复用两次更新。示例调用从隐藏用例中剔除。模型仅接收公开提示。

- 最多 50 个采样批次，正常跑满对应 100 次优化器更新。每 25 批和结束时保存并评估 KodCode 200 题及 MBPP 461 道开发题。用 `--stop-after-batch 3` 可提前停止，也会触发评估。相同代码、配置和目录加 `--resume` 恢复。
- 在 `steps.jsonl` 中核对 `train_reward`（全部尝试）、`selected_reward`（入选组）、`policy_updates`、`mean_length_penalty`、`sampled_tokens` 与 `optimizer_steps`。评测使用隐藏测试 Pass@1、Pass@8 和 0/8 题数。
- 单独验证 Clip-Higher 时，复制 DAPO 配置，仅将 `clip_high` 改为 0.20，使用新输出目录。比较相同更新预算下的逐题配对差异，同时报告采样开销。与历史单次更新 GRPO 直接比无法单独归因给裁剪。

## 本地验证

```bash
python -m unittest discover -s tests -p 'test_kodcode*.py'
```

[目标函数测试](../tests/test_kodcode_dapo.py) 验证正负优势梯度、Token 权重、长度边界、题池隔离和评测参数。[动态采样测试](../tests/test_kodcode_dynamic.py) 在 CPU 小模型上模拟判题中断后恢复，完成 3 批、6 次更新。测试故意使用较大学习率触发两侧裁剪。该结果只说明机制生效，不能作为 MBPP 提升数据。
