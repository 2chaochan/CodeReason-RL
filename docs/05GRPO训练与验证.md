# Stage 2：云端 Dense GRPO 训练与验证

记录日期：2026-12-02。本轮已在 AutoDL 单张 RTX 4090 上完成 300 optimizer steps 的真实执行奖励 Dense GRPO，训练/判题/保存闭环完成。Binary 正式对照和独立最终测试尚未执行。

## 初始化与执行环境

Base 为固定 revision 的 Qwen3-4B-Base，SFT 初始化使用归档最佳 checkpoint-350 adapter。云端以 FP32 比较合并前后 logits，三个 anchor 的最大误差约 `3.39e-5 / 2.86e-5 / 2.86e-5`；通过后保存 BF16 合并模型作为新的只读起点。

两组实验的设计起点应为同一合并 SFT；本轮仅完成 Dense。训练创建新的 RL LoRA，KL 参考策略通过禁用该 adapter 得到 SFT，训练内检查其 logits 不变。原始 SFT 的 NF4 诊断不直接充当本轮 BF16 的功能基线。

实际环境：Python 3.12.3、torch 2.6.0+cu124、transformers 4.57.1、trl 0.28.0、peft 0.17.1、accelerate 1.10.1，代码提交 `ab69444`。AutoDL 容器没有 Docker，GPU 通过 SSH 隧道调用本地 Docker Desktop 的受控执行器；候选代码不在 GPU 宿主直接执行。

## 数据、奖励与配置

使用已验证的 MBPP full train 子集 342 题，validation 子集 87 题；最终 MBPP test 和 HumanEval 本轮未评分。每题保留三项原始测试，prompt 只包含题意及必要函数接口。

Dense 奖励为 `0.1*语法合法 + 0.7*测试通过比例 + 0.2*全部通过`，致命执行状态为零，基础设施故障中止/重试而不记模型零分。

| 参数 | 正式配置 |
|---|---|
| 精度/训练参数 | BF16，新的 LoRA r16 / alpha32 / dropout0 |
| 学习率 / scheduler | 5e-6 / constant |
| Microbatch / 梯度累积 | 1 / 8 |
| Generation batch / 每题候选数 | 8 / 8 |
| 最大 prompt / completion | 512 / 512 tokens |
| temperature / top_p | 0.8 / 0.95 |
| beta / num_iterations | 0.01 / 1 |
| loss / reward scaling | grpo / group |
| seed | 42 |
| 保存与独立验证间隔 | 50 optimizer steps |
| 正式步数 | 300 |

精确配置与所有来源哈希见 [run.json](../reports/experiments/grpo4090-20261202/dense/run.json)。

## 实际结果

| 阶段 | 通过题数 | 验证 Pass@1 |
|---|---:|---:|
| SFT BF16 合并模型 | 51/87 | 58.62% |
| Dense 30 步 pilot | 51/87 | 58.62% |
| Dense 300 步运行选出的最佳权重 | 52/87 | 59.77% |
| Dense 第 300 步最终权重 | 51/87 | 58.62% |

Pilot 与 full 分别从 SFT 重新初始化，不累计为 330 步。正式训练完成 2,400 个候选、300 个采样组，涉及 300 道不同题；116 组非零方差（38.67%），184 组零方差（61.33%）。Adapter 参数确实更新，冻结 SFT reference 检查通过。

含定期验证的 wall time 为 6,526.96 秒（约 1 小时 48 分 47 秒）；allocated 峰值约 9.32 GiB，reserved 峰值约 11.41 GiB。正式 `train_runtime` 也包含循环内 callback 验证，不与 pilot 的纯训练段直接按步作吞吐比较。

最佳版本为第 50 步：`/root/autodl-tmp/outputs/grpo/dense/best_adapter/step-000050-attempt-0/`。该运行的 `adapter/` 是结束时第 300 步权重，两者不能混用。`best_adapter/` 是版本目录集合，`best.json` 指向实际选定版本；评估入口可自动解析。

目前的结论是工程流程完成，选出的最佳权重在验证集净增加 1 道通过题（+1.15 个百分点）。87 题已用于挑选 checkpoint，当前不能报告为独立最终测试提升，也不能据此声称稳健显著改善。完整备份已确认 50–250 步均为 52/87，300 步回到 51/87，最后一步两题改善、两题退化，净提升为零。详见[完整训练诊断](../reports/experiments/grpo4090-20261202/dense/diagnosis.md)。

## 归档与下一步

本地已逐字节保存用户提供的 full metrics、best、run，以及之前的 smoke、pilot 和 SFT 基线指标，核对运行指纹、代码/判题端代码、数据来源和最佳元数据一致。随后收到完整备份，已导入全部六次验证、SFT 逐题预测、rollout/group 日志和 Trainer 状态，独立核验最佳权重字节 SHA256。备份位于忽略目录 `outputs/backups/grpo-dense-20261202.tar.gz`；optimizer checkpoint 未纳入此精简备份，模型权重未加载执行。目录为 [实验归档](../reports/experiments/grpo4090-20261202/README.md)。

优先从云端备份 `dense/best_adapter/`、`dense/adapter/`、配置/源码、`dense/validation/`、训练与奖励日志、SFT baseline 及合并模型 manifest。完成备份后再按需要关闭或释放 GPU；本轮不删除原始 Base、SFT 或训练 checkpoint。

完整验证轨迹、奖励区分度与输出长度已分析。后续使用训练日志分层采样和扩充部分训练测试的 v2 数据，详见 [v2 云端指南](../grpo/RUN_V2.md)；原 v1 实验保留。Binary 对照与最终独立测试仍需另行完成，不能由本轮 Dense 指标替代。
