# KodCode RL 题池 v1

已冻结 **4,000 道**新训练题；纯 CPU 准备与 SandboxFusion 参考解验证，没有启动模型推理或训练。

| 阶段 | 数量 |
|---|---:|
| 作者 RL 来源 | 10,000 |
| 静态候选 | 5,787 |
| 已检查参考解 | 4,032 |
| 参考解门禁未通过 | 14 |
| 冻结入池 | 4,000 |
| 预排候选组访问 | 8,000 |
| 入池参考解原始测试通过用例 | 26,034 |
| 入池参考解隐藏测试通过用例 | 22,030 |

每题1条公开assert，至少2个隐藏测试函数且至少2个实际pytest用例；仅隐藏测试决定未来奖励。与MBPP974和HumanEval164、旧版及宽版SFT以及题池内部进行标准化文本/AST/alpha-AST和保守近文本去重。

来源 [KodCode/KodCode-Light-RL-10K](https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K)，作者 Zhangchen Xu、Yang Liu、Yueqin Yin、Mingyuan Zhou、Radha Poovendran；本筛选衍生题池沿用 CC BY-NC4.0。

数据：`data/processed/KodCode-RL-Pool-v1/`；运行方法与训练路由见 `grpo/KODCODE_POOL.md`。本报告目录保存去重排除、参考解执行、运行时和独立审计记录。未跑到的静态候选不代表失败；末批可能多验证少量题，固定来源顺序中前4,000道通过者入池。

固定schedule每题两次访问，跳过全对/全错组仍消耗一次，训练恢复须持久化游标。本步骤仅准备题池，尚需下一步将pytest奖励与曝光限制接入训练器，不能直接复用旧MBPP equality adapter。冻结461题评测协议及旧SFT基线未修改。
