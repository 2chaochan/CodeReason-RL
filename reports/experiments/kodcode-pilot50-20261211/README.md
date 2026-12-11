# KodCode 50批后台试跑

已启动，当前正在训练，尚未得到25/50批开发集结果。

旧SFT起点，16题×8候选，LR1e-5、KL0，隐藏测试Binary。固定validation87+MBPP train150，每题8次采样；基线复用已有32次结果。25批点估计下降则暂停并诊断公开示例过/隐藏不过；否则继续50批。不会自动跑500批。

进度见progress.json；训练日志逐批同步到steps.jsonl；完成后README会替换为自动判断报告，并同步逐题结果、原始日志归档和训练/开发曲线。

代码及依赖在节点本地临时盘；原模型和旧环境不变，结果持久化到/private/outputs/grpo-kodcode-pilot50-20261211。原始冻结文件换行恢复的证明见frozen-source-restoration.json，协议未修改。

本地电脑、Docker Desktop和18888 SSH/Jupyter隧道需保持运行。
