# v2 之后：学习率单因素实验

**当前下一步依据已更新为 [2026-12-04 八次采样诊断](../reports/experiments/grpo-sampling-diagnostic-20261204/README.md)。** 历史持续失败的 32 题有 23 题在 SFT 和 RL 上均为 0/8，优先准备独立训练数据与经验证示范，复测小幅采样变化，再单独验收 `2×4` 的小规模对照。下方高学习率命令仅用于复现旧实验。

**本对照已完成，暂不扩大该配方预算。** 2e-5在step50/100分别51/87、52/87，原5e-6均为53/87，没有新增通过题。详见[结果报告](../reports/experiments/grpo4090-v2-lr2e5-20261203/README.md)。以下命令保留为实验复现说明，当前最佳仍是原v2的54/87。

当前v2最佳54/87，完整诊断见[报告](../reports/experiments/grpo4090-v2-20261203/dense/diagnosis.md)。本页首先测试学习率是否限制策略改变范围，不承诺达到特定分数。数据、Dense奖励、KL、batch、长度、loss均保持v2原配置。保持本地Docker与18766隧道运行。新增的配置/Markdown文件不会改变判题服务的Python源码指纹，无需因这次更新重启服务。

云端同一终端执行，同步成功后继续：

```bash
source /root/autodl-tmp/grpo-env/bin/activate
cd /root/autodl-tmp/codereason-grpo
git -c http.version=HTTP/1.1 pull --ff-only origin main
```

从原始合并SFT初始化，运行100步pilot，不接着v2 adapter训练：

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python -m grpo.train \
  --model /root/autodl-tmp/models/Qwen3-4B-SFT-GRPO \
  --config grpo/configs/v2-lr2e-5.json \
  --stage pilot --max-steps 100 --reward dense --data-version v2 \
  --output /root/autodl-tmp/outputs/grpo-v2-lr2e5-pilot100 \
  --judge http --http-url http://127.0.0.1:18766 \
  --judge-token-file /root/autodl-tmp/outputs/grpo/desktop-judge-token
```

这是100个optimizer steps、800个候选，step50与100各做一次87题贪心验证。对照是原v2的step50/100（均53/87），不是直接把100步候选与300步最佳比较。学习率提高4倍会同时改变收敛速度与稳定性，观察两次逐题结果、KL、熵、非有限数值与奖励分布，不能只看loss或某个峰值。

完成后保存 `metrics.json`、`run.json`、`best.json`、`trainer_state.json`、`groups.jsonl` 和两个 `validation/.../predictions.jsonl`，再决定是否投入新的300步正式预算。该实验不改变任何既有adapter、数据或结果目录。若输出目录已存在，应更换新目录名。

多题批次、不同loss及扩大训练题库是后续独立实验；当前不提供尚未验收的四题批次长跑命令。不要通过修改已冻结验证测试、读取最终测试答案来提高验证分数。
