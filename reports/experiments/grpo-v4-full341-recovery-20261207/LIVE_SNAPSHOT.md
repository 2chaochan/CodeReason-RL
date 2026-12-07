# 修复版 v4 训练日志快照（未完成）

本地拉取时已记录310个题组、覆盖310道题；141组Dense奖励存在差异，169组同分（54.5%）。这是运行中快照，不是最终结果。

第170步完整验证为53/87，SFT基线52/87；新增通过 `mbpp_validation_562`，没有原本通过题退化。第340步及最终验证尚未包含在这份快照中。

## 建议阅读顺序

1. [train.log](train.log)：实时控制台输出，查看最新优化步、梯度、KL、熵和奖励。
2. [checkpoint-300/trainer_state.json](train/checkpoint-300/trainer_state.json)：截至300步的结构化逐步指标。
3. [groups.jsonl](train/groups.jsonl)：每个题组的均值、方差及是否同分。
4. [rollouts.jsonl](train/rollouts.jsonl)：每个候选的完整代码、逐测试结果、奖励和截断标记。
5. [170步逐题预测](train/validation/step-000170/attempt-0/predictions.jsonl)与[SFT预测](baseline/predictions.jsonl)：核对实际修好和退化的题。

截至300步，平均KL约0.000723、最大约0.00451；平均梯度范数约0.238、平均熵约0.168。这些量说明更新过程，但不能单凭小loss或小KL断定学习失败或学习率过低。每步题目不同，奖励均值的升降也不能直接当作同一道题的学习曲线。

当前可以确认的效率问题是同分题组较多：这类组缺少组内区分的策略梯度信号，仍可能产生KL正则项更新。产生奖励差异也不保证改进迁移到验证题；最终结论还需结合后续完整验证。

本地checkpoint目录仅同步了状态JSON和远端完整性收据，**不是可在本地恢复训练的完整权重目录**；完整checkpoint保存在云端。原始云端输出为 `/private/outputs/grpo-v4-full341-recovery-20261207`。训练仍在进行，最终归档会更新日志和预测文件。
