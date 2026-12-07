# 修复版完整训练池 GRPO：最终结果

341步训练、三次验证及模型归档已完成，全部341道训练题均覆盖。最佳验证53/87，比同环境SFT基线52/87多1题；最终checkpoint为51/87，没有稳定提升。

| 模型/步骤 | 通过 | 相对SFT新增通过 | 相对SFT退化 |
| --- | ---: | --- | --- |
| SFT | 52/87 | — | — |
| step170（最佳） | 53/87 | 562 | 无 |
| step340 | 52/87 | 545、562 | 515、525 |
| step341（最终） | 51/87 | 545、562 | 515、525、529 |

题号均为 `mbpp_validation_` 前缀。全部341个题组中157组有Dense奖励差异（46.0%），生成2728个训练候选。模型参数有更新、冻结SFT reference及模型文件校验通过；完整checkpoint在验证前保存，网络重试和新队列流程正常完成本轮。

完整指标和逐题对照见 [assessment.json](assessment.json)，保存及下载核验见 [completion.json](completion.json)、[post-training-check.json](post-training-check.json)。原始日志为 [train.log](train.log)，候选及测试结果为 [rollouts.jsonl](train/rollouts.jsonl)，组内奖励为 [groups.jsonl](train/groups.jsonl)。`LIVE_SNAPSHOT.md`是此前310个题组时的历史快照，不是最终统计。

本轮同样没有使用500道最终测试选择配置。它不能证明GRPO管线已经有明显学习能力，也不能单凭小KL、非零梯度或参数改变推断泛化原因。后续16题拟合诊断另设目录和配方，避免混淆训练拟合与本轮验证结果。

云端输出：`/private/outputs/grpo-v4-full341-recovery-20261207`。最佳及最终adapter已下载至本地忽略目录 `outputs/backups/grpo-v4-full341-recovery-20261207`，并核对SHA256；权重不提交Git。
