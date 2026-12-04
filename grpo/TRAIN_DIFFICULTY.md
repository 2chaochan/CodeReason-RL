# 当前 SFT 的 MBPP 训练题难度画像

入口：`python -m grpo.profile_train`。对项目去重并已验证的 342 道 MBPP 训练题逐题生成 8 个随机答案，不生成额外贪心答案，不进行训练。不是原始 MBPP 的所有 split，也不是 v2 的 457 个加权位置。v2 的 220 道题采用其冻结测试，其余 122 道沿用 v1 测试；输入 prompt 保持原样。

相对难度仅取决于**当前 SFT、当前采样参数及冻结测试**下的 8 次全过数：

| 难度 | 全过候选数 / 8 | GRPO 学习价值 |
| --- | --- | --- |
| Extreme Hard | 0 | 缺少全过正例；Dense 部分通过仍可能产生相对信号 |
| Hard | 1–2 | 有效，重点训练 |
| Medium | 3–5 | 有效，重点训练 |
| Easy | 6–7 | 有效，已具备较强能力 |
| Mastered | 8 | 本组没有相对优势信号 |

仅 `status=pass` 计入全过数；语法通过、部分测试通过都不计入。原始逐测试结果与 Dense 奖励另行保存。已知规格异常的 `mbpp_train_743` 仍生成与判题，但标记隔离，退出推荐名单及主要难度分布；另提供包含全部 342 题的原始分布。0/8 与 8/8 都是有限采样结果，不是绝对能力判断。

使用相同合并 SFT、BF16、temperature=0.8、top_p=0.95、top_k=0、最多 512 个新 token，seed=42 并按 task_id 派生种子。每题 8 个候选在同一批生成；每个候选独立判题，重复代码保留其采样频次。采用现有 Docker 隔离、镜像、4 worker 和超时策略。基础设施故障不记为候选失败。

```bash
source /private/grpo-env-corex/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
python -m grpo.profile_train \
  --model /private/CodeReason-migration/models/Qwen3-4B-SFT-GRPO \
  --seed 42 --output /private/outputs/train-difficulty/sft \
  --deferred-judge /private/outputs/train-difficulty/judge-identity.json
```

现有 Jupyter 中继会验证本地 Docker、训练题池、双方源码身份。若本机可用 Docker，可省略 `--deferred-judge` 直接本地判题；复合训练题池暂不使用只支持单版本查题的 HTTP/SSH 后端。

两张同型号 GPU 可分别设置可见设备并传 `--num-shards 2 --shard-index 0` / `1`，写入不同目录；每道独立题恰好分配一次，任务种子与分片、执行顺序无关。候选先原子保存再判题；`--resume` 复用冻结候选并校验身份，不因故障重新采样。`--limit` 仅用于 smoke，禁止与完整画像混合汇总。

判题全部结束后：

```python
from grpo.profile_train import merge_shards
merge_shards(['/private/outputs/train-difficulty/shard-0',
              '/private/outputs/train-difficulty/shard-1'],
             '/private/outputs/train-difficulty/combined')
```

合并拒绝题目重叠、缺失、未判完或身份不匹配的分片。产物包括 `metrics.json`、便于筛选的 `difficulty.csv`、Hard/Medium 推荐题 ID 的 `priority_grpo.json` 和 `extreme_hard.json`。推荐名单只是诊断产物，不会自动替换训练集。现有验证集与最终测试不参与该画像。
