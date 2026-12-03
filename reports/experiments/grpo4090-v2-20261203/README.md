# GRPO v2 Dense 训练结果

用户提供的 SFT baseline、30 步 pilot 及 300 步正式训练指标按原字节归档。正式运行指纹 `4556aee1ded47e32498b08adcd530c693f5b89cc43afa77a6f81fa0b90c7beb3`；云端提交 `6ad036f`，本地随后提交仅修正 venv 激活文档，训练源码哈希仍完全一致。

| 阶段 | 验证通过 | 验证 Pass@1 |
|---|---:|---:|
| 本轮 SFT 基线 | 51/87 | 58.62% |
| v1 正式训练选出的最佳 checkpoint | 52/87 | 59.77% |
| v2 30 步 pilot | 52/87 | 59.77% |
| v2 300 步正式训练最佳及结束时验证 | 54/87 | 62.07% |

v2 最佳相对 SFT 净增加 3 道（+3.45 个百分点），相对 v1 最佳净增加 2 道（+2.30 个百分点）。最佳位于 step 300，元数据指向 `best_adapter/step-000300-attempt-0`，adapter 声明 SHA256 为 `dde31c77f5bcbbb8f16a9bd690ace413a6c2094f8cd0dc2948f43c1b2e5e6e7a`。完整备份现已导入，最佳与最终adapter的权重字节SHA256均已核验一致；归档源码也已逐文件核验。

正式训练生成 2,400 个候选、300 个组，覆盖 187 道不同训练题（v2 题库共 220 道，加权采样不保证在 300 步内覆盖全部题）。210/300 组有奖励差异，比例 70%，上一轮正式训练为 116/300（38.67%）。参数更新和冻结 SFT reference 检查均通过。总耗时 8,398.62 秒，约 2 小时 20 分钟，含训练期间六次计划验证。

[`dense/import-receipt.json`](dense/import-receipt.json) 记录本地独立核对：运行指纹、v2 train/validation 数据、判题端版本及数据、训练与判题源码、判题实现、相同 SFT 初始化、与 v1 相同超参数、best/metrics 一致性。原始数据见 [`dense/run.json`](dense/run.json)、[`dense/metrics.json`](dense/metrics.json)、[`dense/best.json`](dense/best.json)，解释范围见 [`dense/assessment.json`](dense/assessment.json)。

这是一次种子下的验证集改善。87 题参与了 checkpoint 选择，不是独立最终测试；不能据此宣称统计显著或稳健泛化提升。净增加三道不等于只改善三道，可能同时存在改善与退化。完整验证轨迹现已核对：53、53、53、51、51、54/87，最终改善545/589/593三题，无最终退化；部分题在中间步骤反复变化。不能因最佳在最后一步推断继续加步必然有效。

下一步保存最佳与最终 adapter、基线、完整验证预测、rollouts/groups、Trainer 状态和配置/源码；核对逐题变化后再按冻结规则开展独立最终测试。Binary 对照尚未完成。本轮同时改变采样和部分训练测试，无法单独归因于某一项。

完整备份诊断、当前瓶颈与后续对照见[诊断报告](dense/diagnosis.md)，可执行的单因素实验见[下一轮指南](../../../grpo/NEXT_EXPERIMENTS.md)。
