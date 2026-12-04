# v3：仅用 SFT 画像中的 Hard、Medium、Easy 训练

训练池冻结为 128 道独立题：Hard 47、Medium 36、Easy 45，全部一题一个均匀采样位置。选择条件为固定 SFT 的八候选画像中全过数 1–7，排除已知异常题。来源与指纹见 [数据记录](../reports/experiments/grpo-data-v3-20261204/README.md)。不承诺筛选后一定提升；模型更新后，各题的相对难度和奖励差异也会变化。

本轮单独检验题库筛选：原始合并 SFT 初始化、新 RL LoRA、Dense、学习率 5e-6、KL beta=0.01、每题 8 候选、每步 8 候选均沿用。暂不同时引入 2×4。配置为 [v3-middle128.json](configs/v3-middle128.json)，先运行 128 个真实奖励优化步、1,024 个训练候选，第 64、128 步各做完整 87 题贪心验证。预期均匀遍历全部训练题，完成后必须核对实际 unique_tasks 与采样日志，不能仅由步数推断覆盖。

先运行同配置的 SFT 基线和 3 步真实奖励 smoke；两者使用独立目录。真实 smoke 的 adapter 不进入后续初始化。128 步阶段在 CLI 中使用 pilot 标签，实际完成生成、真实测试奖励和参数更新，不是 mock。后续扩大预算需依据本轮验证、逐题退化、KL 和题目覆盖决定。

```bash
source /private/grpo-env-corex/bin/activate
cd /private/CodeReason-migration/codereason-grpo
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python -m grpo.train \
  --model /private/CodeReason-migration/models/Qwen3-4B-SFT-GRPO \
  --config grpo/configs/v3-middle128.json \
  --stage pilot --max-steps 128 --reward dense --data-version v3 \
  --output /private/outputs/grpo-v3-middle128-20261204/train \
  --judge relay --relay-dir /private/outputs/grpo-v3-middle128-20261204/queue
```

该命令要求在线判题 worker 已运行。`relay` 是通过既有 SSH/Jupyter 连接传输 JSON 请求/响应的同步后端：GPU 将模型输出和已知 task_id 写入私有队列，已验收本地 Docker 返回逐测试结果，GPU 收到真实奖励后才能继续更新。不新增公网监听，候选和参考代码始终只在受控 Docker 中执行。worker 身份绑定三版数据、源码与既有判题实现；随机 nonce、请求哈希与响应校验防止串批或使用旧响应。故障、超时或错位直接终止请求，不记零分。

也可使用支持 v3 的既有 Docker、HTTP 或 SSH 后端。代码升级后两端必须保持相同源码，HTTP 判题服务需要重启以更新其缓存身份。保留厂商 CoreX Torch，不使用 AutoDL 指南里的 NVIDIA wheel 安装命令。

验证集继续使用原 87 题，文件字节未变；最终测试保持封存。后续报告应比较本轮新平台 SFT 基线和本轮 checkpoint，不能将旧 4090 的峰值直接作为本轮同环境对照。
