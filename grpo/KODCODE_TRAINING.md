# KodCode GRPO 结构 v1

本轮只改代码并做 CPU 验证，没有加载4B权重训练或占用GPU。入口为 `python -m grpo.kodcode_train`，旧 `grpo.train`、fit16、fit64 和历史结果保留。

## 训练结构

| 项目 | 本实现 |
|---|---|
| 起点 | 冻结评测协议内的旧SFT合并权重；逐分片校验SHA256，新加一层RL LoRA |
| 数据 | 冻结KodCode4000题，public_example提示；参考解和隐藏测试不传给采样器 |
| 有效批次 | 默认16题×8候选；备用配置8题×累积2次，仍是16题/128候选一次更新 |
| 生成和显存 | 逐题生成8候选；反向按单候选累积，避免把128条完整计算图同时放入显存 |
| advantage | 每题内部8个Binary奖励独立标准化；不使用跨题均值/方差 |
| 无效组 | 0/8、8/8完全不进loss，且不计入loss分母；仍记录其奖励、长度、熵 |
| 整批无有效组 | 不调用optimizer.step，参数、Adam动量和步数均不变 |
| 曝光 | 固定两轮schedule；全对/全错也消耗一次访问，不补采、不循环、不填充尾批 |
| 奖励 | SandboxFusion执行原始pytest隐藏部分；实际收集数须等于冻结参考解的隐藏用例数，全部通过才得1分 |
| 学习率和KL | LoRA 1e-5、KL=0、常数学习率、weight_decay=0；只更新新LoRA |
| 预算 | 默认最多500个批次、8000次题组访问、64000个候选；实际optimizer更新数可能少于500 |

这里的“步”在日志和checkpoint名称中是 `batch_step`，包括被跳过更新的批次；`optimizer_steps`另行记录真实参数更新次数。每25个批次保存、评测，另保存最终批次，避免全零方差时无限等待评测。

采用单次on-policy更新的GRPO目标（每批采样后、参数更新前完成所有梯度累积），与[TRL0.28单次更新目标](https://huggingface.co/docs/trl/v0.28.0/en/grpo_trainer#computing-the-loss)一致；没有引入跨轮复用答案或多次PPO更新。保留原fit64的逐候选长度平均GRPO归一化，额外只按有效题组数平均。
代码使用原项目固定的Transformers4.57.1/PEFT0.17.1和平台CoreX Torch，不升级驱动、Torch或技能文档示例中的其他版本。

8×2配置验证的是有效批次与梯度归一化。两种配置都已按单候选反向控制内存，不宣称同时容纳16道题的完整计算图；若生成的8候选KV缓存仍超显存，可在**开始新运行前**将配置中的 `generation_batch_size` 改为4/2/1。生成微批大小改变训练随机轨迹，恢复时不可偷偷修改；评测固定8-return采样不变。

## 开发评测

默认 `--eval-mode full461`：MBPP train374 + validation87，均为未参与本次KodCode梯度训练的固定开发题。

试跑可用 `--eval-mode pilot237`：全部validation87 + 从MBPP train374固定随机抽取150题（seed42），不是KodCode训练题150道。选择在采样前确定，ID写入run identity；仅用于开发观察，不能把237题区间当461题主指标。

两种模式均每题8次采样，复用旧SFT提示、seed/block0、temperature0.8、top_p0.95、top_k0、停止符、最大512新token。评测数值与训练配置分开锁定。只判冻结隐藏测试，保留Pass@1、Pass@8、0/8题数；逐题RL8次通过率和已有SFT32次通过率配对，20万次任务级bootstrap给95%区间。不重新跑SFT基线，不读取最终测试成绩选checkpoint。

评测保存逐题候选和判断，遇到沙盒故障从缓存继续，不重新抽取一组更好的答案；训练RNG在评测前后恢复。Judge的执行器、UID、Python、限制和比较策略必须与冻结基线一致，只允许SSH隧道端口不同。

## 本地CPU检查

在已有CPU开发环境下运行：

```powershell
& outputs/grpo-development/venv/Scripts/python.exe -m unittest discover -s tests -p test_kodcode_training.py
& outputs/grpo-development/venv/Scripts/python.exe -m grpo.kodcode_smoke --output outputs/grpo-development/my-kodcode-smoke
python scripts/check_kodcode_training_judge.py --output outputs/grpo-development/my-kodcode-judge.json
```

smoke使用随机微型Qwen3、真实PEFT LoRA和AdamW，强制三批有效组数6/0/6。它验证参数更新、零方差跳过、Adam状态保持、8×2梯度等价、非整批尾部和完整恢复；奖励为明确标注的结构测试Binary，不代表4B模型实际RLVR收益。沙盒奖励验收另用真实Python正负例，且检查4000条参考解均不被候选策略误拒绝。

## 云端命令（本步骤没有执行）

本地保持Docker Desktop和SandboxFusion运行。容器重启后先重新安装临时pytest依赖：

```powershell
python scripts/setup_kodcode_pytest.py
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -R 18081:127.0.0.1:18080 -p 31786 root@10.70.251.39
```

这是原始SandboxFusion API的反向隧道；不要把新训练入口指向旧的18766 MBPP专用HTTP Judge。

云端在已激活的 `grpo-env-corex` 中同步代码，先执行CPU判题验收，无需安装Docker或替换平台Torch：

```bash
cd /private/CodeReason-migration/codereason-grpo
git pull --ff-only origin main
export SANDBOXFUSION_URL=http://127.0.0.1:18081
export CODEREASON_SANDBOX_BACKEND=sandboxfusion
python scripts/restore_frozen_eval_sources.py
python scripts/check_rlvr_judge.py
python scripts/check_kodcode_training_judge.py \
  --output /private/outputs/kodcode-judge-acceptance.json
```

以下才会占GPU并训练；等下一步授权启动时使用。先跑到第25批并完成一次237题开发评测：

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
python -m grpo.kodcode_train \
  --model /private/CodeReason-migration/models/Qwen3-4B-SFT-GRPO \
  --config grpo/configs/kodcode16.json \
  --eval-mode pilot237 --stop-after-batch 25 \
  --output /private/outputs/grpo-kodcode-pilot \
  --sandboxfusion-url http://127.0.0.1:18081
```

备用配置为 `grpo/configs/kodcode8-accum2.json`。输出目录、配置和评测模式启动后绑定；正常续跑同一命令加 `--resume`、去掉 `--stop-after-batch 25`，从最新完整rolling状态继续到原500批上限。
正式运行可在新目录从一开始选择full461。试跑训练后也可单独评测任意已封存checkpoint的full461，无需重训：

```bash
python -m grpo.kodcode_eval \
  --model /private/CodeReason-migration/models/Qwen3-4B-SFT-GRPO \
  --checkpoint /private/outputs/grpo-kodcode-pilot/checkpoint-000025 \
  --output /private/outputs/grpo-kodcode-pilot-full461-step25 \
  --mode full461 --sandboxfusion-url http://127.0.0.1:18081
```

## 输出与恢复

- `run.json`：旧SFT、题池、配置、评测ID、代码与判题环境绑定。
- `steps.jsonl`：每批有效组数、奖励、平均完成长度、平均token熵（nats）、梯度范数、更新/跳过标记、曝光与耗时。
- `batches/000001/`：采样预留、当前策略候选、采样后RNG、隐藏奖励；每次新访问独立采样，不复用上一轮同题答案。
- `recovery/A.pt`、`B.pt`及receipt：每批轮换写入最新LoRA、Adam、RNG、游标和曝光账本；始终保留一个完整旧槽位。
- `checkpoint-000025/`等：每25批封存adapter、tokenizer、训练状态、SHA256清单，可独立加载。
- `evaluation/checkpoint-000025/`：逐题8候选、隐藏判题、Pass@1/8、0/8和配对区间。

断线时不会给0奖励；采样完成但判题失败，可用同一运行 `--resume` 重判已缓存的同一策略候选，不增加曝光。若在采样中途崩溃、只有reservation却没有完整候选，程序会明确停止，禁止自动重抽或从旧checkpoint重置访问次数。恢复使用最新完整rolling状态；不能直接回退旧游标重新刷题。

本轮证据见 `reports/experiments/kodcode-grpo-structural-v1/`。4B GPU显存、吞吐和实际性能提升尚未测试。
