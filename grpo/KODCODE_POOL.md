# KodCode 新 RL 题池 v1

只准备数据、运行 CPU 沙盒参考解门禁；不生成模型答案，不做难度筛选，也不启动训练。
冻结的 MBPP 461 题评测协议和旧 SFT 基线保持原样。

## 来源与许可

使用作者面向 PPO/GRPO 提供的 [KodCode-Light-RL-10K](https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K)，而不是缺少测试的 Alpaca 导出。
固定 revision `dcf78a8bbba9a613b596ce993c4921a38687dfcc`，parquet SHA256
`cd777b078dd700d7e87c2f42ae2cb1d28de91625da92066fffda219eb9193c93`。

原作者：Zhangchen Xu、Yang Liu、Yueqin Yin、Mingyuan Zhou、Radha Poovendran。
原数据 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 许可；本题池是其筛选、提示转换衍生数据，沿用该许可和署名。
论文：[KodCode: A Diverse, Challenging, and Verifiable Synthetic Dataset for Coding](https://arxiv.org/abs/2503.02951)。

## 准备方法

1. 固定 seed42 的来源 ID 哈希顺序，从 10,000 题中挑选，目标 4,000 题。
2. 复用宽版 SFT 的标准化题面、参考代码 AST、标识符归一化 AST 去重；近似文本条件为词集 Jaccard≥0.7 且 SequenceMatcher≥0.9。
   对 MBPP 全部 974 题（含原始 validation90）、HumanEval164 题、旧版和宽版 SFT 检查；题池内部应用相同规则。
   这属于词法和结构去重，不能证明排除了所有语义改写或未知预训练污染。
3. 只保留普通函数接口。选一个参数与预期值均为字面量、无 fixture 的简单 `assert f(...) == ...`，按长度及测试名固定选择。
   提示与冻结协议一致：Problem、Interface、Example、Answer；仅公开这一个示例，不公开参考解和隐藏测试。
4. 隐藏测试保留原 pytest 的 imports、fixtures、参数化和上下文。移除公开测试函数，以及同一 assert 的 AST 完全重复测试函数。
   若重复 assert 藏在复杂函数/辅助上下文中，则保守丢弃该题，避免改写破坏约束。隐藏测试函数少于2个则丢弃。
5. 在现有禁止外网、只读根目录的 SandboxFusion 内运行参考解，原始全测试和转换后的隐藏测试均需全部通过，不能有跳过项。
   pytest 退出码0还不够：必须实际收集足够测试，且通过数等于收集数。错误解、零测试负对照必须拒绝。
   API/基础设施错误重试，仍异常则停止任务；不将断线当参考解错误或0奖励。
6. 只允许当前 CPU 运行时的标准库、numpy 和 pytest；不补丁修正原始答案或测试，不依据模型成绩选题。

## 运行

从项目根目录执行，先保持 Docker Desktop 和已有 SandboxFusion 服务运行：

```powershell
python scripts/download_kodcode_rl.py
python scripts/setup_kodcode_pytest.py
python -m unittest discover -s tests -p test_kodcode_pool.py
python scripts/prepare_kodcode_rl_pool.py --target 4000 --workers 4
```

下载脚本需要 requests，静态准备需要 pyarrow。pytest 固定依赖由宿主下载，再离线解包到沙盒的 `/tmp/codereason-pytest`。
不为沙盒开启外网，也不改只读镜像；容器重启后需重新运行 setup 脚本。pytest 包的 SHA256 记录在报告目录。
参考代码只能通过 SandboxFusion 执行，不能在 Windows 或训练主机直接 import/exec。

中断后可运行同一准备命令，已有参考解门禁会按任务与执行器哈希复用。完成后再次运行只校验冻结文件，不重建题池。
统计和失败原因保存在 `reports/experiments/kodcode-rl-pool-v1/`；进度查看 `progress.json`，最终结果看 `summary.json`。

## 训练数据路由和曝光限制

`data/processed/KodCode-RL-Pool-v1/` 中：

- `prompts.public.jsonl`：唯一允许送给模型的记录，只有题目提示、ID、train标记和曝光上限。
- `tasks.private.jsonl`：沙盒私有记录，含原始与隐藏 pytest、参考解和示例转换记录；不能拼入模型上下文。
- `schedule.jsonl`：两轮固定洗牌顺序，每题最多访问2次，seed分别42和43。
- `manifest.json`：来源、去重、参考解验证统计和上述文件的 SHA256。

下一步训练必须消费一次固定 schedule，并将游标写入 checkpoint，恢复时从游标继续，不能重头再跑。
每次访问用**当前模型**重新生成8个答案；全对/全错组可丢弃梯度，但已经消耗该题一次访问，不能反复补采样直到出现有效组。
最多2次指两次候选组访问，因此每题最多生成16个候选，并非最多2个答案。
严格 Binary 奖励仅依据隐藏测试全部通过，公开例子不能进入奖励。

本步骤的 pytest 执行器用于数据参考解门禁，尚未接入 GRPO 的 reward/断点恢复路径；不得直接用旧 MBPP equality adapter 判 pytest。
下一步需完成新题池 reward 路由、两题组 advantage 独立计算和曝光账本恢复验证后才能启动训练。
MBPP374 + validation87 继续只作冻结开发评测，不混入本题池梯度训练。
