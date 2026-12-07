# v4 完整可用训练池

## 断连后的修复运行

旧目录 `grpo-v4-full341-20261207` 在170步验证前因本地Jupyter请求超时退出而中断，没有可恢复的旧checkpoint，保留原样。修复运行使用新目录 `grpo-v4-full341-recovery-20261207`，配置为 `grpo/configs/v4-full341-recovery.json`，从同一SFT重新开始，数据与奖励不变。

每50步保存完整checkpoint；170/340步及最终步强制先保存再验证。模型、optimizer、scheduler、RNG和Trainer状态均写完后，以哈希收据 `recovery_complete.json` 标记可恢复性；不把仅有adapter的目录当作可续训checkpoint。验证保持训练RNG不变，验证中断后从同一完整节点重载并重做验证。

本地同步worker入口为 `python -m grpo.queue_worker --session-file <本地私有会话JSON> --queue outputs/grpo-v4-full341-recovery-20261207/queue --cache outputs/corex-control/v4-recovery-queue-cache --stop-file outputs/corex-control/v4-recovery-stop-judge`。GET/PUT的短暂网络错误自动退避重试；原子重命名丢失响应时读取最终文件确认，避免重复判题。响应先以哈希缓存到本地，重启worker后仍可回传；身份、内容或判题错误保持失败，不伪造零奖励。

恢复使用相同训练命令、相同输出目录并增加 `--resume-from-checkpoint <输出目录>/checkpoint-N`。程序先核验收据和全部状态哈希，再回退晚于该checkpoint的日志尾段；旧日志保存在 `resume-history/`。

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
