# GRPO v2 数据与下一次云端运行

本页针对首轮 Dense 300 步后的数据改进。旧实验保持 v1，旧配置仍可复现；v2 必须显式传 `--data-version v2`。SFT 模型无需重新训练、重新下载或重新合并。新实验从原来的已合并 SFT 开始，另存输出目录。

## 数据变化

从原 342 道训练题筛选 220 道：115 道历史组内奖励有差异的题、7 道同分部分通过题、32 道全对题、24 道全错题、42 道此前没采样到的题。整数权重分别为 3、2、1、1、1，共 457 个采样位置。115 道有差异题占位置的 75.49%，这是旧日志对应的采样结构，不是新训练的有效梯度比例预测。Trainer 按 seed 打乱位置，每组仍生成 8 个答案，457 个位置不等于 457 道独立题。

同分全对/全错类别按 task_id 与 seed=42 的哈希排序定额保留；不是根据验证题表现筛选。`mbpp_train_743` 的题意要求右旋列表，参考实现却在两个参数不同时丢失/重复元素，暂时隔离，未擅自改标签。20 道语义明确的训练题补充边界、负数、重复元素、对称性或反例测试，原始三项测试与 prompt 均保留。新增测试只覆盖记录的有效输入域，期望值由独立可信公式、枚举或人工列举产生，参考解只在 Docker 中执行。

验证集沿用 v1 的 87 题，文件字节完全相同；本次没有使用验证预测、MBPP test 或 HumanEval 修改训练数据。版本清单见 [`mbpp_grpo.v2.json`](../data/manifests/mbpp_grpo.v2.json)，每题取舍见 [`selection.jsonl`](../data/processed/MBPP-GRPO-v2/selection.jsonl)，验收与离线回放见[数据报告](../reports/experiments/grpo-data-v2-20261202/README.md)。

历史难度来自首轮训练中不同时间的策略采样，不是固定 SFT 的全面难度测定；只扩充了 20 道题的测试。这版旨在减少无区分度采样并改善部分判题覆盖，是否带来能力提升需要新的在线实验确认。奖励公式、学习率和 KL 保持原配置，以便先评估数据变化。

## 1. 本地启动 Docker 判题与隧道

开启 Docker Desktop。仓库已更新时，无需再次 pull。运行本地 PowerShell：

```powershell
Set-Location -LiteralPath 'G:\项目\CodeReason-RL：代码推理模型后训练项目'
python -m grpo.connect_local --start-only
```

如果本地旧服务提示 code differs，需要重启旧判题服务后再运行。不要将接口改为公网监听。AutoDL 每次开机以控制台提供的 SSH 主机、端口为准；填入下列变量，再启动隧道并保持窗口开启：

```powershell
$GrpoSshHost = Read-Host 'AutoDL SSH 主机（不含 root@）'
$GrpoSshPort = [int](Read-Host 'AutoDL SSH 端口')
python -m grpo.connect_local --remote-host $GrpoSshHost --remote-port $GrpoSshPort --forward-port 18766
```

该命令会传输文件凭据，再连接隧道，SSH 密码在终端输入。若停在 Opening reverse tunnel，云端 preflight 才是连通依据。可关闭这个隧道命令（Ctrl+C），改用同一窗口的直接 SSH 命令，保留本地服务：

```powershell
ssh -v -N -T -p $GrpoSshPort -o ExitOnForwardFailure=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 -R 127.0.0.1:18766:127.0.0.1:8765 "root@$GrpoSshHost"
```

## 2. 云端同步与检查

在 AutoDL 的 GPU 终端中操作，使用原先的独立 `grpo-env`：

```bash
source /root/autodl-tmp/grpo-env/bin/activate
cd /root/autodl-tmp/codereason-grpo
git -c http.version=HTTP/1.1 pull --ff-only origin main

export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export GRPO_MERGED_MODEL=/root/autodl-tmp/models/Qwen3-4B-SFT-GRPO
export GRPO_OUTPUTS=/root/autodl-tmp/outputs/grpo-v2
mkdir -p "$GRPO_OUTPUTS"
GRPO_JUDGE_ARGS=(--data-version v2 --judge http --http-url http://127.0.0.1:18766 \
  --judge-token-file /root/autodl-tmp/outputs/grpo/desktop-judge-token)

python -m grpo.preflight --model "$GRPO_MERGED_MODEL" \
  --output "$GRPO_OUTPUTS/preflight.json" "${GRPO_JUDGE_ARGS[@]}"
```

检查报告能加载 220 道 train / 87 道 validation，判题端与云端源码和 v2 数据哈希一致。新端口统一使用 18766。若 GitHub 再发生 TLS 中断，可重试同一命令；仍不通时使用本地准备的增量 Git bundle（`outputs/grpo-transfer/grpo-v2.bundle`，上传后执行 `git pull --ff-only /root/autodl-tmp/grpo-v2.bundle main`）。不要跳过 TLS 验证或强制覆盖云端本地改动。

Bundle 的上传命令在另一个本地 PowerShell 窗口执行，先设置本页第 1 节的主机、端口变量：

```powershell
scp -P $GrpoSshPort .\outputs\grpo-transfer\grpo-v2.bundle "root@${GrpoSshHost}:/root/autodl-tmp/grpo-v2.bundle"
```

## 3. 基线与 30 步 pilot

```bash
python -m grpo.evaluate --model "$GRPO_MERGED_MODEL" \
  --output "$GRPO_OUTPUTS/sft-baseline" "${GRPO_JUDGE_ARGS[@]}"

python -m grpo.train --model "$GRPO_MERGED_MODEL" \
  --stage pilot --reward dense --output "$GRPO_OUTPUTS/dense-pilot" \
  "${GRPO_JUDGE_ARGS[@]}"
```

验证内容未变，但入口会绑定 v2 数据和新判题服务元数据，因此重建这个实验的 SFT 基线；历史 51/87 仍保留。Pilot 为 30 个 optimizer steps。查看 `metrics.json` 的非零方差组、参数更新、耗时和验证结果，`sampling.json` 记录实际送入 Trainer 的独立题数、加权位置和调度哈希。先确认有效组比例是否比上一轮 38.67% 改善；30 组样本很少，不能将一次波动当作稳定能力提升。

## 4. 正式训练与评估

Pilot 确认后执行。仍为原配置 300 步；从同一 SFT 新建 RL adapter，pilot 权重不接入 full：

```bash
python -m grpo.train --model "$GRPO_MERGED_MODEL" \
  --stage full --reward dense --output "$GRPO_OUTPUTS/dense" \
  --baseline "$GRPO_OUTPUTS/sft-baseline" --pilot-run "$GRPO_OUTPUTS/dense-pilot" \
  "${GRPO_JUDGE_ARGS[@]}"

python -m grpo.evaluate --model "$GRPO_MERGED_MODEL" \
  --adapter "$GRPO_OUTPUTS/dense/best_adapter" \
  --output "$GRPO_OUTPUTS/dense-best-validation" "${GRPO_JUDGE_ARGS[@]}"
```

不要使用旧 `outputs/grpo/dense/checkpoint-*` 恢复 v2；数据、采样与代码已经改变。新目录已有文件时使用新目录名，不能覆盖实验身份。回传新基线与 pilot 的指标后，再判断是否值得按默认预算训练 full。新增测试增加判题耗时，真实预算以新 pilot 为准。

Binary 对照仍需在相同 v2 数据、配置与 SFT 起点下独立完成，见[完整指南](README.md)。本页不自动开始最终测试。
