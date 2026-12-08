# 新旧 SFT：MBPP 训练集采样对照

已启动：官方训练集374题 × 每题8候选 = 每个模型2,992候选。使用新宽版SFT内部验证损失选定的 checkpoint450 适配器，未启动强化学习或改选模型。旧SFT全部候选从归档读取，以同一当前SandboxFusion重新判分；模型生成端只接收题目与公开接口，不接收测试或参考答案。

参数沿用旧采样：temperature=0.8、top_p=0.95、top_k=0、max_new_tokens=512、seed42派生逐题种子、一次生成8候选、BF16。新SFT以原Base+冻结LoRA推理，旧归档来自合并SFT；两版训练硬件及数值精度也不同，因此不是纯粹的数据规模因果实验。

| 难度 | 8次完全正确数量 |
|---|---:|
| Extreme Hard | 0 |
| Hard | 1–2 |
| Medium | 3–5 |
| Easy | 6–7 |
| Mastered | 8 |

Binary奖励：所有测试通过为1，否则0。Dense奖励沿用原映射：0.1×语法有效 + 0.7×测试通过比例 + 0.2×全部通过；语法/安全/超时/内存/输出限制等致命状态为0。基础设施错误不记作0分。每题记录binary和dense的组内差异。

报告输出：summary.json（汇总）、paired-results.csv（逐题新旧对比）、tasks.json、old/new/judgements、new/generations。参考答案374题须先全部通过，才开始候选评分。progress.json可查看已判题数。

sft-training-overlaps.json标记宽版SFT训练/验证数据与MBPP train的11道文本/结构重叠题，结构匹配不必然是语义重复。此实验为训练池诊断，不是未见题泛化成绩；后处理会另外汇总排除这些标记题的对照。0/8不代表模型绝不可能解决，单个种子结果有采样误差。

云端 /private/outputs/mbpp374-wide-sft-20261208，job.json和generation.log记录生成进度。本地 outputs/corex-control/mbpp374-wide-scoring.log/.err 为判题进度。云端生成已独立后台运行；本地判题需要电脑、Docker Desktop及Jupyter SSH隧道在线。
