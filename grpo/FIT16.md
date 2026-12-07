# 16题 GRPO 拟合诊断

目的：检验当前4B SFT、TRL、LoRA、真实测试奖励组成的训练管线能否在固定小题库上稳定提高正确候选比例。训练题拟合不代表验证或最终测试泛化。

从已验证v4训练池中，按预先固定的哈希顺序优先挑选历史SFT通过3–5/8的题，再用当前SFT重新采样确认。只冻结确认后全过数1–7/8的16题；最多检查32题，不使用验证结果挑题。校准候选和筛选取舍全部保留。

预先冻结的诊断配方：8轮，每轮16道题，每题由当前更新后的策略新生成8个候选；共128个优化步、1024个新训练候选。全过奖励为1，否则0；学习率5e-5，KL系数0，LoRA r16，其余生成参数0.8/0.95/top_k0、512 token、BF16不变。这是允许拟合的诊断配方，不直接作为生产泛化配方。

TRL num_iterations=1，每次再次访问题目都产生新rollout，不将校准或第一轮答案作为训练数据。每16步保存完整checkpoint并记录策略权重哈希。结束时逐轮检查16道独立题、128个新候选、对应optimizer step，防止误把缓存或重复位置算成新一轮。

在更新前和第32、64、96、128步，使用相同题目的固定评估seed1001重新生成8个候选。固定评估种子用于可比性；每个checkpoint的候选缓存绑定独立策略哈希，不能跨checkpoint复用。评估隔离并恢复训练RNG，不能改变下一轮训练采样。

另预留独立seed2003，对SFT及最终模型各采样8次。它不参与选题、梯度或checkpoint选择。预先定义“明显、稳定拟合”为：最后三个固定checkpoint（64/96/128）的全过候选比例均比SFT高至少10个百分点，且最终独立seed对照也高至少10个百分点。保留全部曲线与逐题结果，不报告单次峰值作为证明。没有达标时如实报告，不能把参数改变或非零梯度当成学习成功。

入口：

```bash
python -m grpo.fit16 \
  --model /private/CodeReason-migration/models/Qwen3-4B-SFT-GRPO \
  --output /private/outputs/grpo-fit16-20261207/fit \
  --data-version v4 --judge relay \
  --relay-dir /private/outputs/grpo-fit16-20261207/queue
```

可显式 `--resume-from-checkpoint <同目录>/checkpoint-N` 恢复相同身份的完整节点，复用冻结题目及SFT评估，不重新挑题；回退未提交日志，补做缺失的checkpoint评估。训练后输出 `selection.json`、每轮 `groups.jsonl`/`rollouts.jsonl`、`curve.json`、`assessment.json`、`metrics.json` 和最终adapter。正式验证/测试题不用于本诊断。
