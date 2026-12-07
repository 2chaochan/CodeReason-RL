# v4 完整可用训练池

从已审核 MBPP 训练池恢复全部可用 341 题，仅排除既有规格异常题743；不按难度筛选，不将验证或测试题加入训练。原始374题中被排除的重复/重叠/需接口适配题仍保留原审核结论。不是将 MBPP 所有划分混合训练。

题目、参考代码及测试继承已通过 Docker 验证的 v1/v2 父记录，20题继续使用已有扩充测试。每题权重统一1；v4清单绑定父记录指纹和精确题目成员。87题验证文件字节与原v1一致，500题正式测试不参与训练和checkpoint选择。

从同一认证合并SFT初始化新的RL LoRA，Dense、5e-6、KL0.01、BF16、每题8候选不变。先验证SFT基线和3步真实奖励smoke，再运行341个优化步、2728个训练候选。验证在170、340及最终341步进行；完成后核对实际独立题覆盖数，不仅凭步数推断。CLI的pilot标签不表示mock，全部使用真实Docker测试奖励。

配置见 `grpo/configs/v4-full341.json`，运行入口：

```bash
python -m grpo.train \
  --model /private/CodeReason-migration/models/Qwen3-4B-SFT-GRPO \
  --config grpo/configs/v4-full341.json \
  --stage pilot --max-steps 341 --reward dense --data-version v4 \
  --output /private/outputs/grpo-v4-full341-20261207/train \
  --judge relay --relay-dir /private/outputs/grpo-v4-full341-20261207/queue
```

需保持现有SSH/Jupyter连接和本地Docker在线，私有同步队列worker提供真实奖励；故障不记零分。源模型不被覆盖，旧实验不重用输出目录。扩大题库不保证验证提升；本轮选定checkpoint后再使用独立正式测试评测SFT与RL。
