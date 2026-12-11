# KodCode50批试跑

固定旧SFT起点；16题×8候选，LR1e-5、KL0，仅隐藏测试Binary。
开发集为固定validation87+MBPP train150，每题8次；SFT基线复用已有32次结果。
下面是开发子集的探索性对照，不替代冻结full461主指标。

| 批次 | 隐藏Pass@1 | 旧SFT | 差值(pp) | 配对95%CI(pp) | Pass@8 | 0/8题数 |
|---|---:|---:|---:|---|---:|---:|
|25|65.8228%|66.6139%|-0.791|[-2.017,+0.422]|83.1224%|40|
|50|67.2468%|66.6139%|+0.633|[-0.765,+2.044]|82.2785%|42|

状态：finished_50；分支：development_point_estimate_up。
下一步：Proceed to the user-defined step5; no additional training auto-started.
训练奖励前5批均值0.7219，末5批0.7500；平均有效组7.26/16；实际更新50次。
全错/全对/有效组：{'all_right': 377, 'effective': 363, 'all_wrong': 60}。独立训练题800道，最多访问1次。
若区间覆盖0，不能把点估计涨跌称作可信提升或退化。
First50 batches visit800 distinct tasks once. Lowering the epoch cap from2to1 would not change these first50 batches.

![训练与开发曲线](training-development-curves.png)
