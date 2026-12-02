# GRPO 本地开发验收

2026-12-02，Windows 本地 CPU。此目录不是 4B 正式训练结果。

- [随机小 Qwen3 的实际 GRPO 测试](tiny-smoke.json)：Torch 2.6.0 CPU、Transformers 4.57.1、TRL 0.28.0、PEFT 0.17.1、Accelerate 1.10.1。
- 两步实际 optimizer 更新，新 LoRA 确实改变，adapter 保存后重载一致。
- 从第 1 步 optimizer checkpoint 恢复至第 2 步，与连续训练最终参数逐项一致；禁用 RL adapter 后冻结参考 logits 不变。
- 用已训练的小 adapter 检查 FP32 merge 前后 logits 一致。
- 奖励是显式 mock，按组位置产生变化；不能把这些数字当作代码正确率或 RLVR 提升。
- [判题 worker 请求检查](judge-worker.json)：本机 health、task_id/completion 请求和三个实际 Docker 测试通过；未测试跨主机 SSH 连接。

纯逻辑检查覆盖题库哈希、组整除、奖励/题目对齐、基础设施故障传播，以及 Binary/Dense 仅奖励映射不同的比较约束。先前实际 Docker 与参考解验收见 [判题实验](../rlvr-judge-20261202/README.md)。

未完成的 GPU 验收：Qwen3-4B SFT 合并、CUDA 显存、生成吞吐、真实在线 GRPO smoke/pilot/full。服务器步骤见 [grpo/README](../../../grpo/README.md)。
