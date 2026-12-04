# GRPO 云端运行指南

当前 SFT 的 342 道训练题八候选画像已完成，排除 1 道已知异常题后 Hard/Medium 共 83 道，见 [难度画像与逐题名单](../reports/experiments/grpo-train-profile-20261204/README.md)；独立入口见 [训练题采样说明](TRAIN_DIFFICULTY.md)。本轮没有启动新训练或替换数据版本。

2026-12-04 已在北航 BI-V150 完成 [SFT 与 step 300 的八次采样诊断](../reports/experiments/grpo-sampling-diagnostic-20261204/README.md)，入口见 [采样诊断说明](SAMPLING_DIAGNOSTIC.md)。迁移到 CoreX 时保留厂商 Torch，不能直接套用本页 AutoDL 的 NVIDIA wheel 安装命令；新平台贪心对照为 52/87 对 52/87。

首轮 Dense 300 步已在 RTX 4090 完成，验证最佳为 52/87，最后一步为 51/87，详情见[实验记录](../reports/experiments/grpo4090-20261202/README.md)。后续采用改进训练数据时，请从 [v2 数据与云端续做指南](RUN_V2.md) 开始；以下默认命令仍绑定原 v1 数据。

本目录只负责 Stage 2。`sft/` 保留原 SFT 训练代码；本轮不修改它，也不覆盖 SFT 模型、adapter 或 checkpoint。共享判题实现仍在 `src/codereason/sandbox/`、奖励在 `src/codereason/rewards/`，不复制两份实现。

当前已完成纯逻辑检查、实际 Docker 判题、429 道 v1 参考解验证，以及随机小 Qwen3 的 CPU GRPO 参数更新/保存/重载/恢复测试。4B SFT 合并、4090 在线 Dense GRPO 与本地 Docker 反向隧道已经云端实测；新数据仍需独立 pilot 确认采样效果与耗时。

## 1. 克隆与独立环境

在实际挂载的数据盘执行。以下路径对应此前 AutoDL 的布局；先用 `df -h` 确认，不要把模型写到容量不足的系统盘。

```bash
cd /root/autodl-tmp
git clone https://github.com/2chaochan/CodeReason-RL.git codereason-grpo
cd codereason-grpo

python3 -m venv /root/autodl-tmp/grpo-env
source /root/autodl-tmp/grpo-env/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r grpo/requirements.txt
python -m pip check
export CUDA_VISIBLE_DEVICES=0
nvidia-smi

export GRPO_BASE_MODEL=/root/autodl-tmp/models/Qwen3-4B-Base
export GRPO_SFT_ADAPTER=/root/autodl-tmp/outputs/sft4090/adapter
export GRPO_MERGED_MODEL=/root/autodl-tmp/models/Qwen3-4B-SFT-GRPO
export GRPO_OUTPUTS=/root/autodl-tmp/outputs/grpo
mkdir -p "$GRPO_OUTPUTS"

python -m grpo.preflight --skip-judge --output "$GRPO_OUTPUTS/environment.json"
```

使用 Python 3.11 或 3.12。CUDA wheel 需与驱动兼容，以上沿用原 SFT 的 CUDA 12.4 路线，安装组合见 [PyTorch 官方历史版本说明](https://pytorch.org/get-started/previous-versions/)；以 `torch.cuda.is_available()` 和实际 preflight 为准。PyTorch 升到 2.6 是为了 Transformers 的 optimizer/RNG checkpoint 重载要求，SFT 环境不升级、不共用。主依赖固定于 `requirements.txt`，每次实际运行另存完整 `pip freeze`；它不是声称已在 AutoDL 验收的环境锁。

GitHub **没有模型权重**。如果仍用原实例，保留上面两个现有路径；换实例时需从自己的备份恢复 Base 与最佳 SFT adapter，不能只 clone 就假定权重存在。Base 需要原 `download_manifest.json`；adapter 必须是已归档最佳 checkpoint-350，其 SHA256 会被核对。MBPP 的已验证小型 train/validation JSONL 随 Git 同步，无需再次下载原始 Parquet 或清洗 KodCode。

## 2. 合并 SFT，保存新的只读初始化

```bash
python -m grpo.merge_sft \
  --base "$GRPO_BASE_MODEL" --adapter "$GRPO_SFT_ADAPTER" \
  --output "$GRPO_MERGED_MODEL"
```

合并在 FP32 下比较三个固定 prompt 的最后位置 logits，验证后转 BF16 保存，记录模型/adapter/文件哈希。不合并 NF4 量化权重。FP32 4B 模型本体约 16 GB，若合并显存不足可使用同一命令加 `--device cpu`，并确保 CPU RAM 足够。输出必须为空目录；失败产物不会被当作已认证模型。

以前的 SFT 诊断使用 NF4 Base + adapter；本轮使用未量化合并模型。必须重做本轮一致精度下的 SFT 基线，不能直接拿旧诊断数字作 GRPO 对照。训练使用此同一 merged SFT，另建新的 RL LoRA；禁用它得到 SFT reference，而不是原始 Base。

## 3. 准备判题后端

首先核实 AutoDL 是否能运行受控 Docker，不假定普通容器实例支持嵌套 Docker。

```bash
docker version
docker pull registry-1.docker.io/library/python@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534
python scripts/check_rlvr_judge.py --output-dir outputs/grpo-judge-acceptance
GRPO_JUDGE_ARGS=(--judge docker)

python -m grpo.preflight --model "$GRPO_MERGED_MODEL" \
  --output "$GRPO_OUTPUTS/preflight.json" "${GRPO_JUDGE_ARGS[@]}"
```

验收不通过时不启动真实代码执行或 RL。不能把 Docker socket 挂到候选容器、使用 privileged，或改成 GPU 宿主直接 `exec/subprocess` 执行候选代码。

如果 AutoDL 不支持 Docker，在一台独立、允许受控 Docker 的 CPU 机器 clone 同一 Git commit，pull 同一镜像，并在其仓库根目录运行相同验收命令。该 CPU worker 只需要 Python 标准库和 Docker，不需要 GPU 或 4B 模型。GPU 机器配置密钥登录与已确认 host key，然后改为：

```bash
# cpu-judge 是你在 ~/.ssh/config 配置好的 alias；不是预先存在的服务器。
# 先手动验证 SSH 登录与 host key，程序不自动跳过 host-key 校验。
GRPO_JUDGE_ARGS=(--judge ssh --ssh-target cpu-judge \
  --ssh-repo /srv/CodeReason-RL --ssh-python /srv/grpo-judge-env/bin/python)

python -m grpo.preflight --model "$GRPO_MERGED_MODEL" \
  --output "$GRPO_OUTPUTS/preflight-ssh.json" "${GRPO_JUDGE_ARGS[@]}"
```

SSH worker 不开放 HTTP 端口，传输 JSON 中只有已知 task_id 与 completion，不接收任意 shell、镜像、挂载或 Docker 配置。服务器按 task_id 取自己已核对哈希的题库，逐测试执行，比较答案并返回结果。客户端检查代码/数据一致性及响应对齐。SSH 连接中断是基础设施错误，不记零分。本地已测试 worker 的 health/判题协议，但没有宣称跨主机 SSH 连接已实测。

如果没有独立 Linux CPU 服务器，可以直接复用已验收的本地 Docker Desktop，通过 SSH 反向隧道连接 GPU；操作见 [AutoDL + 本地判题指南](DESKTOP_JUDGE.md)。该模式使用 `--judge http`，接口仅监听回环地址并要求文件凭据，候选执行仍在本地 Docker 隔离中完成。

## 4. Mock、基线与真实 smoke

Mock 不需要沙盒，不运行生成代码；其按组位置制造的奖励仅用于检查 Trainer，不作为任何实验分数：

```bash
python -m grpo.train --model "$GRPO_MERGED_MODEL" \
  --stage mock --reward dense --output "$GRPO_OUTPUTS/mock"
```

准备好真实判题后建立完整 87 题 SFT 验证基线。可同时测 raw Base，使用同一 prompt、精度、代码提取、贪心生成和测试协议：

```bash
python -m grpo.evaluate --model "$GRPO_MERGED_MODEL" \
  --output "$GRPO_OUTPUTS/sft-baseline" "${GRPO_JUDGE_ARGS[@]}"

# 可选：补齐本项目 Base vs SFT 的独立验证对照。
python -m grpo.evaluate --model "$GRPO_BASE_MODEL" --base-model \
  --output "$GRPO_OUTPUTS/base-baseline" "${GRPO_JUDGE_ARGS[@]}"

python -m grpo.train --model "$GRPO_MERGED_MODEL" \
  --stage smoke --reward dense --output "$GRPO_OUTPUTS/dense-smoke" \
  "${GRPO_JUDGE_ARGS[@]}"
```

真实 smoke 使用 20 道训练题、8 道验证题、3 optimizer steps。它不作为正式能力成绩。Mock 缩短输出至 64 tokens；真实 smoke 与正式配置保持 512 tokens，用来暴露实际显存与判题问题。若需要重跑，使用新的输出目录。

## 5. Pilot 与正式 Binary / Dense

默认 BF16 LoRA r16/alpha32/dropout0，lr=5e-6；每组 8 个答案，generation batch=8，microbatch=1，累积=8；KL beta=0.01，参考为固定 SFT；TRL 显式 `loss_type=grpo`、`scale_rewards=group`，不启用 vLLM。默认每 optimizer step 为一道题的 8 个候选，不能把 300 steps 写成 300 道不同题或只生成 300 个答案。

```bash
python -m grpo.train --model "$GRPO_MERGED_MODEL" \
  --stage pilot --reward binary --output "$GRPO_OUTPUTS/binary-pilot" \
  "${GRPO_JUDGE_ARGS[@]}"
python -m grpo.train --model "$GRPO_MERGED_MODEL" \
  --stage pilot --reward dense --output "$GRPO_OUTPUTS/dense-pilot" \
  "${GRPO_JUDGE_ARGS[@]}"
```

Pilot 各 30 steps，检查 `metrics.json` 中的参数变化、非零方差组、显存、总耗时和验证结果，再决定 GPU 预算和正式步数。若组内全部同分导致没发生参数更新，正式入口会拒绝用这个 pilot 放行。不要把没有梯度的运行记作有效强化学习。

正式训练各自从相同 SFT 重新开始，**不接着 pilot 权重训练**。入口要求完整 SFT 基线与同配置、同奖励的有效 pilot：

```bash
python -m grpo.train --model "$GRPO_MERGED_MODEL" \
  --stage full --reward binary --output "$GRPO_OUTPUTS/binary" \
  --baseline "$GRPO_OUTPUTS/sft-baseline" --pilot-run "$GRPO_OUTPUTS/binary-pilot" \
  "${GRPO_JUDGE_ARGS[@]}"
python -m grpo.train --model "$GRPO_MERGED_MODEL" \
  --stage full --reward dense --output "$GRPO_OUTPUTS/dense" \
  --baseline "$GRPO_OUTPUTS/sft-baseline" --pilot-run "$GRPO_OUTPUTS/dense-pilot" \
  "${GRPO_JUDGE_ARGS[@]}"
```

默认各 300 steps；若 pilot 后决定 500，启动时两组均加 `--max-steps 500`。显存不足时在新配置中同时调整两组的生成批量/组大小/累积或长度，再重建对应基线与 pilot，保持整除关系；不只修改其中一组。真实 GPU 的可运行性和预算以 pilot 为准。

## 6. 恢复、选 checkpoint 与结果

```bash
# 同一配置、同一输出目录恢复。使用实际存在且完整的 checkpoint。
python -m grpo.train --model "$GRPO_MERGED_MODEL" \
  --stage full --reward binary --output "$GRPO_OUTPUTS/binary" \
  --baseline "$GRPO_OUTPUTS/sft-baseline" --pilot-run "$GRPO_OUTPUTS/binary-pilot" \
  --resume-from-checkpoint "$GRPO_OUTPUTS/binary/checkpoint-100" \
  "${GRPO_JUDGE_ARGS[@]}"

python -m grpo.evaluate --model "$GRPO_MERGED_MODEL" \
  --adapter "$GRPO_OUTPUTS/binary/best_adapter" \
  --output "$GRPO_OUTPUTS/binary-best-validation" "${GRPO_JUDGE_ARGS[@]}"

python -m grpo.compare --binary "$GRPO_OUTPUTS/binary" --dense "$GRPO_OUTPUTS/dense" \
  --output "$GRPO_OUTPUTS/comparison.json"
```

恢复检查源码、数据、环境、模型、奖励和配置指纹，并要求 optimizer/scheduler/RNG 文件；不能改 seed、奖励或目标总步数后冒充原运行的恢复。每 optimizer step 恰好完成一个 generation batch，checkpoint 不处在半个 rollout buffer 中。`adapter/` 和 `best_adapter/` 只有权重，不代替 optimizer checkpoint。

每 50 steps 及训练结束时，以固定验证题的单次贪心 Pass@1 选最佳 adapter；同分保留较早者。`adapter/` 是本次结束时权重。`best_adapter/` 内保留独立版本，`best.json` 原子记录当前最佳版本、步数和哈希，保存中断不会覆盖之前的最佳权重；`grpo.evaluate --adapter .../best_adapter` 自动解析该指针。正式验证用 87 题，smoke 仅 8 题，不能混报。

`run.json`、完整环境、源码快照、`rollouts.jsonl`、`groups.jsonl`、逐步验证预测与 `metrics.json` 保存到指定 output。日志同时记录 Binary、Dense、测试通过比例、全通过标志、截断情况和零方差组；恢复后累计日志保留，metrics 的计数注明当前调用片段。模型、checkpoint 和大日志不上传 GitHub，只回传小型报告和必要备份。

判题版本与奖励定义见 [04判题系统与奖励](../docs/04判题系统与奖励.md)。本入口只接触训练/验证子集，不提供最终 MBPP test / HumanEval 调参入口。最终 benchmark 应在实验与选择规则固定后单独进行。

## 本地检查与版本依据

```bash
python -m unittest discover -s tests -q
# 在独立 CPU 开发环境运行；输出仅为随机小模型 mock 接口测试。
python -m grpo.dev_smoke --output outputs/tiny-grpo-new \
  --report outputs/tiny-grpo-new-report.json
```

实际本地证据见 [grpo-local 实验记录](../reports/experiments/grpo-local-20261202/README.md)。依赖与接口核对依据为 TRL [v0.28 GRPO 文档](https://huggingface.co/docs/trl/v0.28.0/en/grpo_trainer)、[固定版本 Trainer 源码](https://github.com/huggingface/trl/blob/v0.28.0/trl/trainer/grpo_trainer.py) 和 [配置源码](https://github.com/huggingface/trl/blob/v0.28.0/trl/trainer/grpo_config.py)。
