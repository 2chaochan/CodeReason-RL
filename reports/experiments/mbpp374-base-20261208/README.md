# Base Model：MBPP 训练集 374 × 8 评分

已启动原始 Qwen3-4B-Base，固定revision与SFT训练所用Base相同，校验全部基础权重SHA256；明确不加载任何SFT/GRPO适配器。仅推理，不更新参数。

沿用旧SFT和宽版SFT的同一374题及公开接口提示词，每题8个候选，temperature=.8、top_p=.95、top_k=0、512输出token，seed42派生相同逐题种子。使用同一SandboxFusion、Binary/Dense奖励及原2秒测试限制；基础设施错误不记为零。评分前验证原对照实验的沙盒runtime一致，复用其通过的374题参考答案校验和旧SFT判分，并核对每题数据、候选、沙盒绑定。

后台输出summary.json（old=旧SFT、new=此次Base）、逐题判分、progress.json；完成后自动生成three-model-summary.json、three-model-per-task.csv和本报告的三模型对照表，另列去除11道宽版SFT重叠标记后的评分。这是训练池诊断，不是未见题泛化评估。

云端 /private/outputs/mbpp374-base-20261208，job.json/generation.log为生成进度。本地 outputs/corex-control/mbpp374-base-scoring.log/.err为评分日志。保持本地Docker和SSH/Jupyter隧道在线以继续评分；云端生成独立后台运行。
