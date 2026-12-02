# RLVR 判题与参考解验证

2026-12-02，本地 Windows + Docker Linux 后端完成；未进行模型训练或最终测试集评测。

- [协议与奖励说明](../../../docs/04判题系统与奖励.md)
- [实际 Docker 验收](acceptance.json)、[验收日志](acceptance.log)：14 项检查全部通过，无跳过。
- [参考解逐题结果](reference-validation/references.jsonl)、[验证汇总](reference-validation/summary.json)、[运行来源](reference-validation/run.json)：429/429 道通过，1,287 项原始测试全部通过，批量耗时约 415 秒。
- [单题 smoke / resume 汇总](reference-smoke/summary.json)：恢复后仍一条证据，未标记为正式可训练数据。
- [奖励数值表](reward-table.json)：三测试下各通过比例与致命状态示例。
- [正式数据 manifest](../../../data/manifests/mbpp_grpo.verified.json)：训练 342、验证 87；输出至 `data/processed/MBPP-GRPO-Verified/`，原始静态候选集保留。

Binary：全部测试通过为 1，否则为 0。Dense：`0.1*语法合法 + 0.7*测试通过比例 + 0.2*全部通过`。语法、安全、超时、内存与输出超限统一为零；基础设施故障不产生数值奖励。

镜像、实现、配置、静态题库与验收报告哈希均绑定在验证指纹中。结果只说明参考解符合当前原始测试，不是 Base、SFT 或 GRPO 的正确率成绩。
