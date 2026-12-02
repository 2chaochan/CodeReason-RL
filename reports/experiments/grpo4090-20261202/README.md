# RTX 4090 云端 Dense GRPO 实验

2026-12-02 完成：SFT 合并、87 题 SFT 基线、3 步真实 smoke、30 步 pilot、300 步 Dense 正式训练。GPU 在 AutoDL，本地 Docker 经 SSH 反向隧道提供隔离判题。SFT 原有训练产物保持独立。

| 阶段 | Optimizer steps | 验证题数 | 通过 | Pass@1 |
|---|---:|---:|---:|---:|
| SFT 基线 | — | 87 | 51 | 58.62% |
| Dense pilot | 30 | 87 | 51 | 58.62% |
| Dense full 的验证最佳权重 | 300 步运行内的第 50 步 | 87 | 52 | 59.77% |
| Dense full 最后一步权重 | 300 | 87 | 51 | 58.62% |

Pilot 与 full 各自从同一合并 SFT 初始化开始，不能将两者连成一条 330 步曲线。Smoke 仅验证 8 题，不放入正式性能对照。

## 正式训练

- [运行配置](dense/run.json)、[完整指标](dense/metrics.json)、[最佳版本指针](dense/best.json)、[导入核查](dense/import-receipt.json)、[结果解读](dense/assessment.json)。
- 300 optimizer steps，2,400 个候选，300 道不同训练题，116/300 组非零方差；184/300 组零方差（61.33%）。
- Adapter 参数变化与冻结 SFT reference 不变的训练内检查均通过。
- 总耗时 6,526.96 秒，约 1 小时 48 分 47 秒，包含训练期间验证；GPU allocated 峰值约 9.32 GiB，reserved 峰值约 11.41 GiB。
- 最佳权重为 `best_adapter/step-000050-attempt-0/`，SHA256 为 `9ce5cb1736de26b671438ab139fffdc3e902c0108148287183452366a943693f`。完整备份已保存至本地忽略目录 `outputs/backups/grpo-dense-20261202.tar.gz`，已逐字节核验所选权重 hash；权重未加载执行。

运行指纹、源码、判题端源码、数据 manifest、原始 Base revision 与 SFT adapter 来源均已核对一致，best.json 与 metrics 内嵌最佳结果一致。正式源码提交为 `ab69444`。

## 解释范围

当前最佳 checkpoint 仅观察到验证集净增加 1 道通过题（+1.15 个百分点）。这批 87 题用于选择 checkpoint，不是最终测试集成绩，不能据此宣称稳健泛化提升或统计显著。逐题变化已从完整备份核对，见下述诊断。

完整备份进一步确认：50–250 步全部为 52/87，同分保留第 50 步；第 300 步回到 51/87。相对 SFT，第 300 步两题改善、两题退化，净提升为零。详细的逐题、奖励区分度与训练机制分析见 [完整诊断](dense/diagnosis.md)。52/87 不能标作 final adapter 成绩。

Binary 对照、独立最终测试和下一轮改进实验仍待完成。当前不根据近零 GRPO loss 判断收敛。

## 前置证据

- [SFT 基线](sft-baseline/metrics.json)
- [真实 smoke](dense-smoke/metrics.json)
- [30 步 pilot](dense-pilot/metrics.json)、[pilot 评估](pilot-assessment.json)

选定权重、最终权重、源码/配置与逐步验证/rollout 日志已备份。下一轮的数据改进另存为 [v2 训练题库](../../../grpo/RUN_V2.md)；Binary 对照与最终测试仍待完成。
