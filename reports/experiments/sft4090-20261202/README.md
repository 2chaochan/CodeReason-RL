# SFT4090 实验归档

归档于 2026-12-02；训练实例为 AutoDL RTX 4090 单卡，Qwen3-4B-Base 的 CodeAlpaca-3K QLoRA SFT。

- [本轮工作说明](../../../docs/02SFT训练与验证.md)
- [训练指标](training/metrics.json)、[训练配置及环境](training/run.json)、[实际平台配置](training/config.4090.json)
- [训练状态与 loss 历史](training/trainer_state.json)、[控制台指标事件](training/console-metrics.log)
- [完整实际依赖记录](training/requirements.actual.txt)（含镜像本地构建路径，不是可移植安装锁文件）
- [对照汇总](evaluation/summary.json)、[评估协议与来源](evaluation/run.json)
- [Base 逐题结果](evaluation/base.jsonl)、[SFT 逐题结果](evaluation/sft.jsonl)
- [归档来源与逐文件哈希](import-manifest.json)
- [训练与验证曲线](../../figures/sft4090-20261202-loss.png)（[SVG](../../figures/sft4090-20261202-loss.svg)）

训练完成 366 步，最佳 checkpoint=350；验证 loss=0.349323。对照 token 加权 loss 为 Base 0.460797、SFT 0.355599。前20条生成语法通过率为60%和100%。这些是参与模型选择的验证集诊断，不是独立 Pass@1。

本地 adapter 位于仓库 `models/adapters/sft4090-20261202/`，原始备份位于 `outputs/backups/sft-handoff.tar.gz`，原始控制台日志位于 `outputs/imported/sft4090-20261202/`。这些目录被 Git 忽略，不上传权重或备份包。原始基座仍由固定 revision 下载，未包含在本次结果包内。
