# SFT 初步对照

2026-12-02：本脚本已在 AutoDL RTX 4090 上完成本轮对照，结果和实际运行源码见 [实验归档](../reports/experiments/sft4090-20261202/README.md)。

evaluate_sft.py 比较同一 NF4 量化基座禁用/启用 SFT adapter 的结果。读取正式训练保存的 run.json，检查基座 revision、tokenizer 词表和验证数据 SHA256。模型保持 eval 模式；两组使用同一 prompt、贪心生成、长度限制与 seed。不会执行生成代码。

在平台的 sft/ 目录中，激活已有训练环境后运行：

```bash
source /root/autodl-tmp/sft-env/bin/activate
export CUDA_VISIBLE_DEVICES=0
python evaluate_sft.py --config config.4090.json \
  --adapter /root/autodl-tmp/outputs/sft4090/adapter \
  --output-dir /root/autodl-tmp/outputs/sft4090-comparison \
  --generation-limit 20
cat /root/autodl-tmp/outputs/sft4090-comparison/summary.json
```

默认在全部 153 条验证样本上计算 teacher-forced completion loss，对前 20 条保存 Base/SFT 生成与 AST 语法统计。generation-limit=153 可生成全部题，=0 可只比较 loss。max-new-tokens 默认 512。脚本拒绝覆盖已有结果，重跑必须使用新的 output-dir。训练保存的 adapter 父目录必须保留 run.json。该脚本支持现有 config.4090.json，模型路径从配置读取。

结果：

- summary.json：逐样本平均 completion loss、按答案 token 加权的 loss、生成语法通过率和达到长度上限的比例、各组总耗时。语法率的分母仅为实际生成题数。
- base.jsonl、sft.jsonl：逐题 loss 与生成结果，用 validation_line 对齐原验证数据；原始 output 仅参与 loss，不提供给生成 prompt。
- run.json：模型、训练指纹、数据、生成协议、软件版本和脚本哈希。

loss 越低仅说明对这些参考答案拟合更好，语法正确也不等于功能正确。153 条已用于选 checkpoint，这里是验证诊断，不能视为独立测试。该对照为量化基座与量化 SFT adapter；不能冒充未量化模型的评测。其 token 加权 loss 与训练 Trainer 的逐样本平均 loss 口径不同，不能直接混比。

HumanEval/MBPP Pass@1 仍需完成评测数据隔离检查、统一题型适配、参考解核验及沙盒验收；当前未提供真实功能评分命令或 GRPO 就绪结论。不要在 AutoDL 主进程直接 exec/运行模型生成代码。

本地已通过 11 项数据/诊断逻辑测试、语法编译和 CLI 检查。实际量化模型加载、adapter 禁用/启用与 GPU 推理未在本机验证，首次需在平台检查日志和显存。
