# T4 单卡 SFT 运行说明

本包面向 Linux、Python 3.10/3.11、单张 T4。方案为 Qwen3-4B-Base + NF4 double quant + FP16 QLoRA。当前为待平台 GPU 验证的候选环境，不是已经实机验证的依赖锁。

本实现使用 Transformers Trainer + PEFT，自行构造 completion-only labels；不依赖 TRL，不改变 SFT 目标。保持 Alpaca 答案原文，不执行数据或生成代码。153 条 test.jsonl 在本次实验中定义为 validation，仅用于 eval_loss 与 checkpoint 选择，不能再作为独立最终测试集。未额外筛成纯函数任务，仍含片段和类定义。MBPP/HumanEval 污染审查尚未完成，不能宣称它们已完成独立性核验。

如果通过 GitHub 克隆仓库而不是解压上传包，先在 sft/config.json 中把 train_path 改为 `../data/processed/CodeAlpaca-3K/train.jsonl`、validation_path 改为 `../data/processed/CodeAlpaca-3K/test.jsonl`，再从 sft/ 目录执行命令。默认配置的 `../data/train.jsonl` 和 `../data/test.jsonl` 对应此前上传的数据包布局。其余模型和 outputs 路径保持相对于仓库根目录。

## 1. 解压与环境

网盘根目录在算力环境中应映射为 /private，先实际确认。数据包与本代码包都在 /private 解压；代码包有 codereason-sft/sft/ 前缀，与数据包的 codereason-sft/data/ 合并。不要把数据解压到 sft/data/。

```bash
cd /private
python3 -m zipfile -e codereason-sft-data.zip .
python3 -m zipfile -e codereason-sft-code.zip .
cd /private/codereason-sft/sft
nvidia-smi
df -h /private
free -h
python3 --version

# 使用平台的 Python 3.10/3.11。若默认不是这两个版本，先停止并调整环境。
python3 -m venv /private/codereason-sft/venv
source /private/codereason-sft/venv/bin/activate
export HF_HOME=/private/codereason-sft/hf-cache
export PIP_CACHE_DIR=/private/codereason-sft/pip-cache
export TMPDIR=/private/codereason-sft/tmp
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$TMPDIR"
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
python -m unittest test_data -v
```

CUDA 镜像标签不代表驱动版本。以上使用 PyTorch 官方 CUDA 12.4 wheel，需驱动支持；不要在有冲突的系统 Python 中混装。venv 模块缺失或 wheel 无法安装时，保留报错再调整，不要强行覆盖系统环境。

## 2. 下载模型

```bash
python download_model.py
```

默认写入 ../models/Qwen3-4B-Base。默认 revision 固定为 906bfd4b4dc7f14ee4320094d8b41684abff8539，与本地 tokenizer 检查一致。脚本下载 safetensors 权重、索引、配置与 tokenizer，保存 download_manifest.json。请用此脚本下载以便训练核对来源。不要下载 Instruct、GGUF、GPTQ 或 AWQ 版本。训练和生成只读本地模型，不自动联网下载。

## 3. 环境和数据检查

```bash
python train.py --preflight
```

检查 CUDA、单卡、依赖版本、数据条数及 SHA256、tokenizer 与序列长度，输出 length-report.json，不加载模型权重。超过 max_length 的完整样本会列出行号，绝不截断答案。默认正式训练遇到超长样本会停止；根据报告提高 config.json 的 max_length（需要重新测显存），或明确接受排除后在 smoke/full 命令中都加 --allow-length-filter。报告同时记录训练与验证实际保留分母。preflight 本身不验证训练可运行。

本地真实 tokenizer 检查：训练集最长 409 tokens、验证集最长 247 tokens；max_length=1024 时无排除。完整记录见 local-tokenizer-report.json（仅 tokenizer 和数据检查，未下载模型权重或训练）。

## 4. 短跑验证

```bash
python train.py --smoke
python generate.py --model-path ../models/Qwen3-4B-Base \
  --adapter ../outputs/sft-t4-smoke/adapter --output smoke-generation.txt
```

smoke 使用前 64 条训练样本、前 16 条验证样本，跑 3 个 optimizer steps，梯度累积临时为 1，保存到独立的 sft-t4-smoke。检查 metrics.json 的 loss 有限、adapter_parameters_changed=true、显存峰值及 wall_seconds；generate.py 在新进程重载 adapter，仅生成文本。短跑的 3 步时间不代表正式训练单步耗时，因为正式梯度累积为 16。确认结果后再正式运行。

## 5. 正式训练

建议在 tmux 中运行，避免断开终端中止训练。没有 tmux 时先确认平台允许安装或使用其终端保活能力。

```bash
python -u train.py 2>&1 | tee ../outputs/sft-t4-console.log
```

若使用管道，请先执行 `set -o pipefail`，确保报错退出码不被 tee 隐藏。首轮训练默认 batch=1、累积=16、2 epochs、lr=1e-4、LoRA r16/alpha32/dropout0.05、seed42。每 50 步验证和保存，保留最多两份常规 checkpoint（最佳 checkpoint 也会保留），以验证 loss 选择最佳 adapter。按不排除数据估算约 366 optimizer steps，实际以 Trainer 输出为准。

脚本拒绝覆盖已有输出目录。重跑 smoke 也须指定新 --output-dir，或从 checkpoint 恢复。配置内的路径相对配置文件，命令行路径相对当前工作目录。

```bash
# 将 checkpoint-N 换成实际存在的目录；原配置、代码与数据必须保持一致。
python train.py --resume-from-checkpoint ../outputs/sft-t4/checkpoint-N
```

恢复训练前仍构造相同 LoRA，由 Trainer 恢复 adapter、优化器、scheduler、随机状态和步数。需要同版本依赖。smoke 的恢复同样加 --smoke。尚需平台实际验证恢复流程，不能仅凭文件存在宣称验证通过。

## 6. 产物与限制

- outputs/sft-t4/adapter/：从最佳 checkpoint 保存的 adapter 与 tokenizer，不是完整 4B 模型。加载时需要本次固定 revision 的基座。
- checkpoint-N/：可断点恢复的训练状态；adapter/ 本身不含优化器，不能作为精确恢复点。
- run.json、requirements.actual.txt、source-*、length-report.json、metrics.json、trainer_state.json：配置、模型 revision、数据 hash、代码 hash、真实环境、训练日志与资源指标。
- 尚未提供合并导出。T4 上先验收 adapter；后续从原始未量化基座合并为 FP16/BF16，并检查与 adapter 推理的差异，不能直接把 4-bit 合并结果作为下一阶段标准基座。
- 未实现沙盒评测，生成程序不执行代码，验证 loss 不是 Pass@1。SFT 训练不依赖 Docker。
- FP16 的稳定性、SDPA、实际显存、耗时、模型加载及断点恢复需要真实 T4 验证。显存不足时保留日志，优先缩短长度（记录排除样本）或调整配置，不改动原数据文件。

接口依据：
- https://huggingface.co/docs/transformers/v4.57.1/main_classes/trainer
- https://huggingface.co/docs/transformers/v4.57.1/quantization/bitsandbytes
- https://huggingface.co/docs/peft/v0.17.0/en/package_reference/peft_model
- https://pytorch.org/get-started/previous-versions/
