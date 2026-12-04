# v3 中间难度训练子集

从 [当前 SFT 的训练题画像](../grpo-train-profile-20261204/README.md)中选出 Hard 47、Medium 36、Easy 45，共 128 道独立训练题。每题 8 次采样中全过 1–7 次，单次静态画像下存在对错差异；训练后是否仍有差异、是否改善验证分数，必须实测。

每题权重统一为 1，128 题即 128 个位置。Extreme Hard、Mastered、已知异常题 743 不进入本轮训练。只用训练画像筛选，未根据验证预测选择题目。原始候选与判题记录在筛选前重新检查了身份、内容哈希、测试对应关系及完整性。

题目 prompt、参考代码和测试严格复用其已验证 v1/v2 父记录。没有新增可执行参考代码或测试，所以引用原有 Docker 验证证据，不声称本次重新执行了 128 道参考解。每题父记录指纹及证据链绑定在版本清单中；加载时核对父记录、全过次数范围、题库成员、均匀权重与原始模型身份。

87 道 validation 直接复制原 v1 文件字节，既有验证/最终测试不参与训练筛选。输出见 [版本清单](../../../data/manifests/mbpp_grpo.v3.json)、[训练题](../../../data/processed/MBPP-GRPO-v3/train.jsonl)、[选择记录](../../../data/processed/MBPP-GRPO-v3/selection.jsonl)。冻结指纹为 `e2c3f72bd59ce35a65f08c59c101c2e8b9c5856e09ea432217dcbdf59b9487d3`。

构建入口 `python scripts/prepare_grpo_v3.py`；已存在时只校验，不覆盖。训练计划见 [v3 运行说明](../../../grpo/RUN_V3.md)。本文件只证明数据子集已准备与验证，不是训练结果报告。
