# 第3步：提示格式A/B（已冻结并启动后台推理）

当前提示已经含函数签名，没有目标assert。本轮只新增第1条原始assert，不重复签名。Base两臂都用相同的3-shot（官方prompt分割1/2/3题）和相同停止符；旧SFT两臂均不加3-shot。示范按固定ID顺序选取，并排除与目标题规范化题面/标识符归一化AST完全重叠；没有用模型输出选示范。

目标为原87 validation + 全374 train，461题、4臂，每题32采样并附独立贪心1次，总60,852候选。temperature=.8、top_p=.95、top_k=0、max_new_tokens512；每题固定4个8候选块，按seed42/task_id/block设种子。提示上限2048，检查长度，不截断。停止符为换行后### Problem/Instruction/Interface/Input/Answer，原文与停止截断均保留。

两套判分：全部原始测试，以及排除已展示第1个assert后的剩余隐藏测试。原提示臂也使用相同隐藏子集。报告样例通过但剩余测试失败的数量，避免把样例记忆当泛化。每个模型、每个拆分单独统计0/32题数差，减少>=5为事前明显阈值；比较Base3shot与旧SFT的配对差值，但追平不能因果证明SFT只教格式。诊断协议不会覆盖原正式成绩。当前未运行训练。

模型/输入/代码哈希：protocol.json；完整公开提示：public-prompts.jsonl（仅目标第1条测试）；剩余参考/测试只在本地private-tasks.jsonl；examples.json含冻结3-shot来源。云端生成sft_wide/prompt_ab.py；本地评分scripts/score_prompt_ab.py。运行前需SSH/Jupyter隧道及本地SandboxFusion健康，故障不计零奖励。

云端计划目录/private/outputs/prompt-ab-20261210，独立于此前所有输出。生成supervisor只在GPU可用与数据部署成功后启动。若两卡可用，Base和旧SFT各占1卡；单卡则依次运行。后台日志与job.json可查状态；已确认2026-12-10后台supervisor启动，Base位于GPU0，旧SFT位于GPU1；job.json记录updates=0。

部署时恢复云端缺少的libmpi.so.40对应libopenmpi3t64；保留厂商Torch不重装。当前两张32GiB BI-V150空闲预检通过。Docker Desktop进程重启后，本地SandboxFusion验收/runtime核对已恢复。机器重启、隧道或Docker关闭会影响后续判题；不将基础设施失败算作0分。
隐藏指标排除了与示例AST完全相同的重复测试：train713的test2、train862的test1；对应原始测试仍用于全部测试统计。

判题首次在候选评分前被代码哈希检查拦截：Jupyter文本上传把源文件末尾1处CRLF转LF。source-normalization-proof.json记录原始/部署哈希，并验证除换行外逐字节一致；模型、协议均相同。已保存scoring-attempt0-run.json与错误日志，未删除/更换答案，未修改云端生成源码或协议；评分按显式绑定的LF哈希恢复。
