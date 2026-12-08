# 固定87道验证题：四模型统一对比

已冻结模型后启动，无新增训练：Base（原Qwen3-4B-Base固定revision）、旧SFT、宽版新SFT（内部SFT验证损失选定step450）、旧SFT+GRPO（fit64，64题×8Epoch，最终step512）。所有权重/适配器哈希在云端加载前校验。

使用项目v4固定87道validation，提示词/接口/测试不变。云端只接收公开题目和接口，参考答案与测试留在本地。四模型合计11,484个候选：每题独立贪心1次，加32次采样。采样统一temperature=.8、top_p=.95、top_k=0、max_new_tokens512、BF16，每题分4个8候选批次，以seed42、task_id和block派生固定种子，保证重启不因已完成题数改变后续采样。

| 指标 | 定义 |
|---|---|
| Greedy Accuracy | 贪心候选全部通过测试的题目比例 |
| 采样Pass@1 | 每题32个候选的完全通过比例，再对87题平均 |
| Pass@8 | 对每题成功数c，计算1−C(32−c,8)/C(32,8)，再平均 |
| Pass@32 | 32次中至少1个完全正确的题目比例 |

另存固定前8个候选的经验覆盖率first8_empirical_pass_rate，避免将其与利用32个候选估计的Pass@8混淆。本实验只评估这组采样预算，不可从0/32推断绝对不会。

SandboxFusion使用同一运行版本与原奖励/2秒测试限制，参考答案87题需全部通过才评分；基础设施故障中止，不记零分。缓存候选原文，失败恢复不根据判分重新抽样。各模型完成后写metrics.json及partial-summary.json，全部完成后写summary.json、per-task.csv并更新本表。

87题历史上已参与配方开发与观察，不是全新最终测试。宽版SFT冻结前已保留全部90道MBPP validation用于静态排除；此处继续用原87题，不按新结果改题、改checkpoint或调整参数。无法认证未知Base预训练污染不存在；SFT训练精度/硬件不同，不将差异只归因为数据宽度。

云端 /private/outputs/validation87-four-model-20261209，job.json、base.log/old_sft.log/wide_sft.log/old_sft_grpo.log为状态及生成日志。本地 outputs/corex-control/validation87-scoring.log/.err为判分日志。保持算力实例、本地Docker和SSH/Jupyter隧道在线；云端生成独立后台进行。
