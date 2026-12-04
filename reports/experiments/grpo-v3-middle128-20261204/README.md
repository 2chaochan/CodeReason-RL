# v3 中间难度题：128 步真实 GRPO 结果

**本轮没有提高冻结验证集的贪心通过率。** 同环境 SFT 基线 52/87，第 64 步 52/87，第 128 步 51/87。最佳 adapter 为第 64 步，保持与基线相同的通过题集合；最终相对基线没有新增通过题，退化 `mbpp_validation_525`。不能将训练中的奖励差异直接解释为验证能力提升。

| 检查点 | 贪心通过 | 相对 SFT 新增通过 | 相对 SFT 退化 |
| --- | ---: | ---: | ---: |
| 新平台 SFT 基线 | 52/87（59.77%） | — | — |
| step 64（最佳） | 52/87（59.77%） | 0 | 0 |
| step 128（最终） | 51/87（58.62%） | 0 | 1 |

## 实际执行

- 从原始已认证合并 SFT 初始化新的 RL LoRA，没有接着旧 RL adapter 训练。此前 3 步真实奖励 smoke 使用独立输出，未作为本次初始化。
- v3 的 Hard 47、Medium 36、Easy 45 共 128 道独立训练题，全部均匀权重 1；Extreme Hard、Mastered 和已知异常题 743 均未进入本轮。题库见 [冻结数据记录](../grpo-data-v3-20261204/README.md)。
- 完成 **128 个 optimizer steps、128 个题组、1,024 个训练候选**，实际覆盖 **128/128 道训练题**；99/128（77.34%）题组存在 Dense 奖励差异。一次筛题中的 1–7 次全过不能保证后续重新采样始终有差异。
- 保留学习率 5e-6、Dense、KL beta=0.01、每题 8 候选、每步 8 候选、BF16、最多 512 个新 token、seed 42。核对安装版 TRL 的有效参数为 temperature=0.8、top_p=0.95、top_k=0。未同时引入 2×4。
- 128 步在 CLI 使用 pilot 标签，但完成真实模型生成、受控 Docker 判题奖励、反向传播和 LoRA 更新，不是 mock。实际训练含验证耗时约 81.2 分钟，峰值已分配显存约 8.74 GiB。
- 第 64、128 步各完成原冻结 87 题贪心验证，最终测试仍未启用。没有把验证题或验证候选回灌训练。
- 训练 adapter 参数发生变化；禁用 RL adapter 后 SFT reference 保持一致；训练结束重新校验合并模型全部文件哈希、源码及 adapter 哈希，通过。完整检查见 [post-training-check.json](post-training-check.json)。

## 判题与运行条件

北航 Iluvatar BI-V150，CoreX Torch 2.10.0、Transformers 4.57.1、TRL 0.28.0、PEFT 0.17.1、Accelerate 1.10.1。基线使用同型号 GPU，训练使用单 GPU。版本与身份以 `baseline/run.json`、`train/run.json` 为准；实验源码 commit 为 `3d6bc3a31da9ca709067faa26c33f16e40dc257e`。

通过既有私有 Jupyter/SSH 连接进行同步队列 RPC，本地已验收 Docker 使用既有镜像、4 worker 和逐测试隔离规则。模型输出只在 Docker 中执行。队列校验 nonce、请求内容哈希、版本数据及响应对应关系；没有新增公网监听，基础设施故障不记作零奖励。SFT 基线和真实 smoke 的身份与更新检查通过后才启动本轮。

题库筛选和均匀权重共同构成此次数据变更；没有在本平台同预算重跑原 v2 对照，因此本结果说明该 128 步配方未超过同环境 SFT，不能据此证明所有中间难度训练均无效。当前也没有证据支持直接承诺延长训练会产生明显提升。

## 保存位置

- [assessment.json](assessment.json)：两次验证相对 SFT 的逐题改善与退化。
- `train/`：完整运行身份、训练日志、128 个题组、1,024 个候选、checkpoint 验证预测与源码快照。
- `baseline/`：新同环境 SFT 的 87 题预测与指标；`smoke/`：真实奖励验收。
- [completion.json](completion.json)：训练与验证完成、模型下载及 SHA256 核验状态。
- 远端原始输出：`/private/outputs/grpo-v3-middle128-20261204`。
- 最佳与最终 adapter 已下载至本地忽略目录 `outputs/backups/grpo-v3-middle128-20261204/best` 和 `final`，均核对远端 SHA256；使用时需要同一合并 SFT 模型。权重不提交 GitHub。

本轮所有既定训练、验证和归档已完成。下一项实验需要单独选择并冻结配置；本轮没有继续扩大训练预算。
