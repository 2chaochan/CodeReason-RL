# 验证题正确解可采样性诊断

用途：比较同一合并SFT与原v2的step300，确认持续失败题在既定采样预算下能否得到可奖励的正确解。只读取冻结validation，不访问最终MBPP test或HumanEval，不更新模型权重，也不把验证候选回灌训练。

每个模型在87题上各生成一次贪心答案及8个随机候选；采样temperature=0.8、top_p=0.95、top_k=0、max_new_tokens=512、BF16、seed=42。共1392个随机候选，另加174个新平台贪心结果。贪心Pass@1是主指标，逐题记录0–8次通过数，至少一次通过比例仅作为诊断；0/8不能证明模型不会，一次命中也不足以判断稳定能力。

每题从全局seed和task_id派生固定种子，与任务完成顺序无关。生成结果先原子保存到 `generations/{task_id}.json`，判题另存 `judgements/{task_id}.json`；断线后只复用已生成候选，不因判题失败重新采样。`--resume`要求模型、adapter哈希、数据、参数、源码、包版本与判题身份一致，缓存内容亦校验哈希与候选索引。统计只包含已完成判题任务，并明确 `complete`、`generated_tasks`、`judged_tasks`，不会将未判题记录记零。

现成HTTP判题隧道可使用以下入口，各模型使用独立新目录：

```bash
python -m grpo.sample_diagnostic \
  --model /private/CodeReason-migration/models/Qwen3-4B-SFT-GRPO \
  --data-version v2 --samples 8 --seed 42 \
  --output /private/outputs/sampling-diagnostic/sft \
  --judge http --http-url http://127.0.0.1:18766 \
  --judge-token-file /root/autodl-tmp/outputs/grpo/desktop-judge-token
```

RL组使用同样参数，额外加 `--adapter /private/CodeReason-migration/outputs/grpo-v2/dense/best_adapter`，输出改为另一个目录。入口自动解析best.json并核对adapter与SFT初始化、冻结验证数据的一致性。`--limit 1`仅用于小规模验收，不作为87题实验结果。

也支持Jupyter中继模式：远端使用 `--deferred-judge /path/to/judge-identity.json`，通过现有SSH/Jupyter连接回传已经落盘的候选，由本地已验收Docker逐测试执行，再原子回传判题。该身份文件绑定本地Docker环境、v2数据与双方源码哈希；候选/参考代码始终只在受控Docker内执行。中继工具和会话凭据位于本地忽略目录 `outputs/corex-control/`，不提交Git。

中继结束后无需加载模型即可重新汇总和比较：

```python
from grpo.sample_diagnostic import summarize, compare
summarize('/private/outputs/sampling-diagnostic/sft')
summarize('/private/outputs/sampling-diagnostic/rl-step300')
compare('/private/outputs/sampling-diagnostic/sft',
        '/private/outputs/sampling-diagnostic/rl-step300',
        '/private/outputs/sampling-diagnostic/comparison.json')
```

比较拒绝未完成实验或除RL adapter外还存在身份差异的实验。持续失败的32题名单来自既有SFT和六次验证贪心轨迹，仅用于分层分析，所有87题仍使用相同预算。单次实验只提供描述性证据，有变化的题需更换采样种子复测，再决定跨题批次或数据/示范的后续投入。
