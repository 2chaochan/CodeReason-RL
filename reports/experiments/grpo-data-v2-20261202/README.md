# GRPO v2 训练数据验收

本版本依据首轮 Dense 训练日志修改训练数据与采样分布，不改 SFT、不修改验证集或最终测试集。上一轮结果和解释见[首轮报告](../grpo4090-20261202/README.md)。云端命令见 [RUN_V2](../../../grpo/RUN_V2.md)。

## 筛选与采样

原训练集 342 题，首轮只采样到 300 题，其中 116 题的八个候选出现不同 Dense 奖励。先隔离有明确语义冲突的 `mbpp_train_743`：题目要求右旋列表，参考 `list1[-m:]+list1[:-n]` 在 m!=n 时无法保持列表长度。其余类别用固定 seed=42 的 task_id 哈希排序选择，不读取验证预测。

| 类别 | 独立题数 | 每题采样权重 | 采样位置 |
|---|---:|---:|---:|
| 历史奖励有差异 | 115 | 3 | 345 |
| 相同部分通过奖励 | 7 | 2 | 14 |
| 历史全对保留 | 32 | 1 | 32 |
| 历史全错保留 | 24 | 1 | 24 |
| 此前未采样 | 42 | 1 | 42 |
| 合计 | 220 | — | 457 |

每题决定记录在 [`selection.jsonl`](../../../data/processed/MBPP-GRPO-v2/selection.jsonl)。115 道历史有差异题占采样位置的 75.49%；它们来自训练过程中不同时间的策略，不代表新 SFT 起点的固定难度或未来在线有效组比例。权重通过重复数据位置实现，TRL 保留完整八候选组，位置每轮按 seed 打乱。重复位置不计作新增独立题。

## 补充测试与参考解

20 道语义明确的训练题共新增 239 项测试，保留每题原始三项测试、原 prompt 和来源标识。其余 200 道题沿用原测试。扩充后训练题共 899 项测试，220 个参考解在实际 Docker 中全部通过；没有在本地宿主或 GPU 宿主执行参考代码。

可信期望值来自独立公式、有限穷举或人工结果表，不是在宿主运行参考解获取。范围涵盖空序列（定义明确的函数）、重复项、负数、零、最小合法输入、严格/非严格关系、位运算、组合计数与罗马数字。为避免源数据语义歧义，正平方数不加入零，Jacobsthal 不加入 n=0，LCM 只取正整数，连续序列长度只取非空列表等。

逐题输入、期望值和输入约定见 [`test-review.jsonl`](test-review.jsonl)，参考解完整结果见 [`references.jsonl`](references.jsonl)。来源与生成脚本、训练日志、运行环境、数据文件哈希绑定在 [`mbpp_grpo.v2.json`](../../../data/manifests/mbpp_grpo.v2.json)。全套构建由 `python scripts/prepare_grpo_v2.py` 完成，需要相同 Docker 验收环境；遇到参考解失败或基础设施错误不会发布可训练版本。

验证集直接复制原 87 题文件字节，SHA256 仍为 `247a5287e47fc743de606afda48dc7f0c1751b9eb54f116d1a4092c8420498a4`。没有借助验证失败案例生成训练测试，也没有读取 MBPP test 或 HumanEval 来筛题。

## 工程验收

- [`unit-tests.json`](unit-tests.json)：45 项工程测试中 39 项通过，6 项 Docker opt-in 测试按默认配置跳过。Docker 参考解与回放证据单独记录，不将这些跳过项算作真实执行验收。
- [`weighted-trainer-smoke.json`](weighted-trainer-smoke.json)：固定 TRL 0.28.0，在随机小 Qwen3 CPU 模型上以 4 道独立题、7 个加权位置完成 2 步训练，保存/重载 adapter、合并、从 step 1 恢复至 step 2；恢复权重与不中断训练完全一致，冻结参考不变。此项使用 mock 奖励，不是在线 RLVR 成绩。
- [`http-routing-check.json`](http-routing-check.json)：经过真实鉴权本地 HTTP 服务调用 Docker，同一道 `move_zero` 题在 v1 执行 3 项测试，在 v2 执行 15 项测试，均通过。服务按数据版本选择自己的题库，响应也绑定版本，避免仅云端读取新数据而远端仍判旧测试。
- [`cpu-api-preflight.json`](cpu-api-preflight.json)：独立开发环境检查 Trainer API、配置和 v2 数据身份；没有进行 GPU 检查。新云端运行仍需 preflight 和 30 步 pilot。

## 旧候选离线回放

测试在回放之前冻结，回放使用这 20 道训练题的 160 个旧候选（139 个不同的题目/代码组合），只执行新增测试，原测试结果来自原日志。原测试全过的 97 个候选记录中，6 个在新增测试上失败；20 组均保持非零奖励差异，各组不同 Dense 奖励取值数量之和从 44 增至 52。6 个失败记录对应 6 个不同的题目/代码组合，仍然只是训练样本回放。

详细结果在 [`candidate-replay.jsonl`](candidate-replay.jsonl) 与 [`replay-summary.json`](replay-summary.json)；回放脚本为 `scripts/replay_grpo_v2.py`。

回放用于检查测试对历史候选的区分，不代表训练后的模型成绩。不会按回放得分挑选测试、修改验证集或宣称泛化改善。新增测试也会增加判题耗时，在线收益和预算以新 pilot 为准。
