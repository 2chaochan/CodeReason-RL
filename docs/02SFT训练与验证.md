# Stage 1：SFT 训练与验证记录

归档日期：2026-12-02。本轮目标是完成 Qwen3-4B-Base 的小规模代码 SFT，形成可保存、重载并交接给 RLVR 的训练产物。训练在 AutoDL 执行，本地负责代码开发、数据与结果归档。现已完成正式训练和初步 Base/SFT 对照，没有启动 RL。

## 1. 本轮完成的工作

1. 阅读项目参考计划，确定使用独立 CodeAlpaca-3K 数据；整理 GitHub 与平台上传包，保留数据来源、划分与哈希记录。
2. 原先针对 T4 准备 QLoRA；实际切换至单张 RTX 4090 24GB 完成训练。保留 NF4 double quant + FP16 计算方案，没有做全量微调。
3. 实现 `sft/train.py`，使用 Transformers Trainer + PEFT，手动构造 completion-only labels。加入数据 SHA256 检查、长度统计、短跑模式、checkpoint 保存/恢复入口、参数更新检测和真实环境记录。
4. 实现固定 revision 的基座下载、adapter 重载生成，以及 Base/SFT 验证诊断。平台网络问题分别通过 AutoDL 学术加速、禁用 Xet 下载和调整 pip 软件源处理。
5. 先完成 3 步短跑和 adapter 重载生成，再执行正式 2 epochs / 366 步训练；以 SFT 验证 loss 选择最佳 checkpoint。
6. 在全部 153 条验证样本上计算 Base/SFT 答案 loss，对前 20 条生成答案并统计语法与长度上限情况。完成静态案例审查，未执行模型生成代码。
7. 将正式 adapter、实际运行配置、环境、日志、源码快照和对照结果归档至本地；大文件与可提交的小型实验记录分开保存。

主要实现入口：`sft/train.py`、`sft/data_utils.py`、`sft/download_model.py`、`sft/generate.py`、`sft/evaluate_sft.py`。运行说明分别见 [SETUP](../sft/SETUP.md) 与 [EVALUATION](../sft/EVALUATION.md)。

## 2. 模型、数据与实际环境

基座为 `Qwen/Qwen3-4B-Base`，固定 revision：

```text
906bfd4b4dc7f14ee4320094d8b41684abff8539
```

| 数据 | 条数 | 本轮用途 |
|---|---:|---|
| CodeAlpaca-3K/train.jsonl | 2,916 | SFT 训练 |
| CodeAlpaca-3K/test.jsonl | 153 | 实际作为验证集，选择 checkpoint 和初步诊断 |
| CodeAlpaca-3K/all.jsonl | 3,069 | 完整数据存档，不整体加入训练 |

原数据保持 `instruction/input/output` 三字段。训练时将题目及非空 input 拼接为 `### Problem / ### Input / ### Answer` 模板，output 作为监督答案，末尾加入 EOS；prompt 与 padding 的 labels 为 -100。真实 tokenizer 检查训练最长 409、验证最长 247 tokens，max_length=1024 时没有排除或截断样本。

数据保留原有循环片段、类定义等任务，没有另行筛成纯函数数据。按规范化题目与答案分组拆分，seed42；这不保证排除了所有语义近重复。数据清单见 [split manifest](../data/manifests/codealpaca_3k.split.json)。

以下为正式训练 `run.json` 的实际环境，而非此前建议的镜像配置：

| 项目 | 实际值 |
|---|---|
| 平台 / GPU | AutoDL / NVIDIA GeForce RTX 4090 24GB，单卡 |
| Python | 3.12.3 |
| PyTorch / CUDA runtime | 2.5.1+cu124 / 12.4 |
| Transformers / PEFT | 4.57.1 / 0.17.1 |
| Accelerate / bitsandbytes | 1.10.1 / 0.48.1 |
| huggingface-hub / safetensors | 0.35.3 / 0.6.2 |

完整 `pip freeze` 含镜像自带的 Conda 本地构建路径，只是环境证据，不能直接当作跨机器可安装的 lock 文件。

## 3. 正式训练配置与结果

| 参数 | 值 |
|---|---|
| 训练方式 | NF4 double quant + FP16 QLoRA |
| LoRA | r=16，alpha=32，dropout=0.05 |
| target_modules | q_proj、k_proj、v_proj、o_proj、gate_proj、up_proj、down_proj |
| 可训练参数 | 33,030,144；日志所示约占总参数 0.8145% |
| batch / 梯度累积 | 1 / 16，单卡有效 batch 16 |
| epochs / optimizer steps | 2 / 366 |
| 学习率 / scheduler | 1e-4 / cosine，warmup_ratio=0.03 |
| 最大长度 / seed | 1024 / 42 |
| 保存与验证间隔 | 每 50 步 |
| checkpoint 选择 | 验证 loss 最低，结束时加载最佳权重 |
| gradient checkpointing | 开启，use_reentrant=False |

| 正式训练结果 | 值 |
|---|---:|
| 训练平均 loss | 0.3454023427 |
| 最佳验证 loss | 0.3493230343 |
| 最佳 checkpoint | checkpoint-350 |
| 最终训练步数 | 366 |
| train_runtime | 3,626.3888 秒，约 60 分 26 秒 |
| wall_seconds（含最终验证） | 3,646.7440 秒，约 60 分 47 秒 |
| peak_allocated_bytes | 5,673,136,128，约 5.28 GiB |
| peak_reserved_bytes | 6,322,913,280，约 5.89 GiB |
| adapter_parameters_changed | true |

最终 `adapter/` 保存的是最佳第 350 步权重。训练到 366 步不代表最终交付 adapter 使用最后一步。trainer_state 中第 366 步的最终验证是重新评估已加载的最佳模型。

![正式训练与验证 loss](../reports/figures/sft4090-20261202-loss.png)

曲线来自原始 trainer_state：训练曲线为日志间隔内的 loss，验证曲线为每50步评估；第366步对已加载最佳模型的重复验证不画入训练轨迹。验证 loss 从第50步的0.358307降至第350步的0.349323。

源码提供断点恢复入口，本轮结果没有保存中断后恢复的实机证据，不将其记为已完成恢复验收。结果包包含正式模型重载生成的 `generation-check.txt`；内容为 add_numbers 函数，仅验证重载与生成链路。

## 4. Base 与 SFT 初步对照

两组使用同一加载的 NF4 量化基座，通过禁用/启用 SFT adapter 对照；相同 prompt、固定 seed、贪心生成，max_new_tokens=512。

| 指标 | Base | SFT |
|---|---:|---:|
| 验证 loss 样本数 | 153 | 153 |
| 逐样本平均 completion loss | 0.4905158893 | 0.3493230617 |
| 按答案 token 加权 completion loss | 0.4607969737 | 0.3555993992 |
| 生成样本数 | 20 | 20 |
| 生成内容的语法通过率 | 60%（12/20） | 100%（20/20） |
| 生成达到长度上限比例 | 5%（1/20） | 0%（0/20） |
| 每题平均生成 tokens | 103.45 | 37.30 |

token 加权 loss 相对下降约 22.8%；153 条中 150 条的参考答案 loss 下降、3 条上升。token 加权值与逐样本均值口径不同，不与训练日志中的 eval_loss 混为一个指标。

静态案例：

| 验证行号 | 观察 |
|---|---|
| 7：列表最大值 | Base 仅输出 `9`，SFT 输出通用函数。 |
| 9：整数字符串判断 | Base 继续编造新题直到长度上限，SFT 在函数后停止。 |
| 20：数组对应元素相加 | Base 写死样例结果，SFT 输出循环函数。 |
| 6：子串后内容提取 | Base 用 split 后取第二段，SFT 用 find 与切片，能够保留后续重复分隔符。 |
| 10：数值是否为整数 | 两组均偏向类型判断；按参考答案口径，3.0 应为真，仍有边界问题。 |

这些结果支持本轮在参考答案拟合、代码输出格式和停止行为上的改善，不代表独立功能正确率提升。AST 可解析不等于完成题意；例如常量 `9` 也可通过语法检查。153 条已参与 checkpoint 选择，20 条生成不是独立 benchmark，当前没有 HumanEval/MBPP Pass@1。静态审查也发现原参考答案中的错误注释（第4条首字母、第14条平均值），本轮没有据此改写数据或重新训练。

## 5. 本地归档位置

| 路径 | 内容 | GitHub |
|---|---|---|
| `reports/experiments/sft4090-20261202/training/` | 正式指标、run.json、训练状态、实际配置/环境、源码快照和提取的指标日志 | 提交 |
| `reports/experiments/sft4090-20261202/evaluation/` | Base/SFT 逐题输出、summary、评估配置及实际评估源码 | 提交 |
| `reports/experiments/sft4090-20261202/import-manifest.json` | 原结果包与提取文件 SHA256、来源映射、跳过文件及校验记录 | 提交 |
| `models/adapters/sft4090-20261202/` | 最佳 adapter 权重、tokenizer 与配置；权重文件约 132.2 MB | 仅本地 |
| `outputs/imported/sft4090-20261202/` | 原始训练与评估控制台日志 | 仅本地 |
| `outputs/backups/sft-handoff.tar.gz` | 用户提供的完整结果包，约 1.63 GB；内含嵌套备份，未重复展开 | 仅本地 |

导入过程只读取 JSON、文本与权重字节，不加载 pickle、不执行归档中的代码。数据哈希、训练/评估源码哈希、训练指纹与 checkpoint 元数据均已核对。adapter 是增量权重，需要配合上述固定 revision 的原始基座加载。本轮没有导出合并后的全量 SFT 模型，也不要求本地具备训练能力。

详细数据见 [实验索引](../reports/experiments/sft4090-20261202/README.md)。导入脚本为 `scripts/archive_sft_results.py`。

## 6. 后续交接

本轮 SFT 结束，保留现有产物，下一阶段优先跑通 RLVR 项目闭环。以 MBPP train 的题目与测试构造执行奖励，先做 GRPO 小步短跑，再按用户目标推进 300–500 步。完整 SFT 合并模型如有需要，在算力平台内保存，不必下载到本地。

GRPO、真实执行奖励和模型合并尚未实现或运行。现有 Docker 沙盒代码可供复用，`subprocess` 仅作为调用方式，timeout 本身不构成隔离。参考 [RLVR 交接说明](SFT阶段交接_RLVR.md) 接续工作。
