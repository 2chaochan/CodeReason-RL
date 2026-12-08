# 宽版 CodeAlpaca SFT：2026-12-08

用户授权恢复较宽的数据分布，在独立目录重训一版 SFT；保留原 3,069 条数据、SFT、GRPO 和日志。

原候选源为 7,646 条 Case 5 保留版，包括原 3,069 条和补回的 4,577 条待审/有争议样本。它们不是全部经过执行验证的正确答案。本实验不重复严格质量过滤，保留待审状态和逐条来源，检验恢复宽度是否有价值。

冻结前排除 MBPP 的 test/validation/prompt 和 HumanEval 的静态文本/AST/近似重叠，以及精确重复，共 22 条。余下 7,624 条按归一化指令、同答案和标识符归一化 AST 联通分组，seed 42 做约 95/5 划分：训练 7,243，验证 381。训练中原版 2,888 + 补回 4,355；验证中原版 164 + 补回 217。静态排查不能保证消除所有语义重叠或预训练污染。MBPP 测试结果已在前轮观察过，不再称为全新未见测试。

从原始 Qwen/Qwen3-4B-Base 固定 revision 906bfd4b4dc7f14ee4320094d8b41684abff8539 开始，重新初始化 LoRA。使用 CoreX BF16 LoRA；旧模型是 NVIDIA NF4/FP16 QLoRA，因此后续差异不能单独归因于数据。LoRA r16/alpha32/dropout0.05，七个投影层，lr1e-4，2 epochs，batch1/累积16，cosine/warmup3%，max_length1024，只监督答案。预检最长训练样本1000 token，验证488，零截断、零长度过滤。

每50步记录内部验证损失并保存可恢复检查点；仅用内部验证损失选最佳模型。训练/验证 loss 曲线不是代码通过率或泛化正确率曲线。当前任务不运行新的基准测试，也不启动 GRPO。

云端代码：/private/CodeReason-migration/codereason-sft-wide
云端产物：/private/outputs/sft-wide7646-20261208
- job.json：后台状态与进程
- smoke/、smoke.log：3步兼容检查
- train/、train.log：完整训练；adapter/ 是按内部验证损失选出的新 SFT 适配器
- train/checkpoint-*/complete.json：包含优化器、调度器、RNG 等文件哈希的完整性凭据
- train/update-confirmed.json：实际参数变化证据
- train/loss-history.json、loss-curves.png：训练/验证损失

后台 supervisor 通过 smoke 后自动开始正式训练；异常写入 failed，不会改参数后偷偷重跑。云端训练不依赖本地电脑持续在线。本地 archive.py 在电脑、隧道在线时自动下载最终适配器并校验 SHA256，连接中断会重试。结果同步到本报告目录，基础模型权重留在云端。
