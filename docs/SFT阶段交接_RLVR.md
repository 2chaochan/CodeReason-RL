# SFT 阶段交接：转入 Stage 2 RLVR

更新日期：2026-12-02。目标优先级：跑通 SFT → 可验证执行奖励 → GRPO → 结果对比的项目闭环，不继续扩展 SFT 或清洗范围。此文件是状态交接，不代表 RL 代码已实现。

## 已完成

- GitHub：https://github.com/2chaochan/CodeReason-RL 。SFT 数据/训练提交 e2f1b99；验证对照脚本提交 350da60。
- 基座：Qwen/Qwen3-4B-Base，固定 revision 906bfd4b4dc7f14ee4320094d8b41684abff8539。
- 数据：CodeAlpaca-3K，train=2916，test=153。153 条实际作为 SFT validation 选 checkpoint，不能作为独立最终测试。all=3069 是完整存档。
- AutoDL 单张 RTX 4090 24GB，NF4 double quant + FP16 QLoRA，LoRA r16/alpha32/dropout0.05，batch1、累积16、lr1e-4、2 epochs、seed42、max_length1024。真实 tokenizer 最长 train409 / validation247，无样本排除。
- 正式训练完成 366 步，训练耗时 3626.3888 秒；含最终验证 wall_seconds=3646.7440060498193；train_loss=0.345402342699916；最佳 eval_loss=0.349323034286499；adapter_parameters_changed=true。
- 最佳 checkpoint=/root/autodl-tmp/outputs/sft4090/checkpoint-350；adapter/ 按脚本逻辑保存最佳权重，不是最后一步的独立全量模型。
- 显存 allocated 峰值 5673136128 bytes；reserved 峰值 6322913280 bytes。
- 后训练诊断：153 条 token 加权 loss Base=0.4607969737192603，SFT=0.35559939917866307；逐样本平均 Base=0.49051588929556555，SFT=0.34932306174529726。20 条贪心生成语法通过率 60%→100%，达到长度上限比例5%→0%。这不是功能正确率或独立 Pass@1。
- 评估文件与数据/脚本 hash 已核对一致；150/153 条参考答案 loss 下降；静态审查看到停止行为、输出完整函数有所改善，但仍存在边界/接口问题。没有执行生成代码。
- 评估 run.json 中实际版本：torch2.5.1+cu124、transformers4.57.1、peft0.17.1、bitsandbytes0.48.1。训练的完整真实环境以平台 requirements.actual.txt 为准，不要按早期镜像截图推断。

## 平台路径

```text
/root/autodl-tmp/models/Qwen3-4B-Base/             原始基座与 download_manifest.json
/root/autodl-tmp/codereason-sft/sft/              实际代码、config.4090.json
/root/autodl-tmp/codereason-sft/data/             train.jsonl、test.jsonl、manifest
/root/autodl-tmp/sft-env/                         训练环境
/root/autodl-tmp/model-download-env/              独立下载环境
/root/autodl-tmp/outputs/sft4090/                 正式产物
/root/autodl-tmp/outputs/sft4090-console.log       正式日志
/root/autodl-tmp/outputs/sft4090-comparison*/      对照结果（具体目录以平台为准）
```

本地工作区：G:/项目/CodeReason-RL：代码推理模型后训练项目。正式结果已归档至 reports/experiments/sft4090-20261202/，其中 training/run.json 是训练配置，evaluation/run.json 是评估配置。最佳 adapter 与 tokenizer 已从用户提供的结果包导入 models/adapters/sft4090-20261202/；原始结果包位于 outputs/backups/sft-handoff.tar.gz。详见 docs/02SFT训练与验证.md。

## 本地备份与模型保存

- 本地优先备份 adapter/、训练与评估配置/日志/指标、sft/代码。不要求本地训练，不必下载原始4B基座或合并全量模型。
- 若需要合并，合并动作及输出在算力平台数据盘内完成，供 RL 读取；合并不等于下载到电脑。当前尚未实现或执行合并。
- 不在本轮清理或删除平台原始基座、adapter、checkpoint。是否保留 SFT optimizer checkpoint 可待备份后决定。
- AutoDL 正常关机保留数据，释放实例会删除数据；留意控制台释放倒计时。现有云端 checkpoint 不能代替异地备份。

## Stage 2 的已知材料与待实现内容

- 现有脚本只有 SFT 与验证诊断；尚无 merge_sft/train_grpo 正式入口，也没有完成平台 GRPO smoke。
- 本地 MBPP full 原始数据已保存，来源 revision=4bb6404fdc6cacfda99d4ac4205087b89d32030c。split 为 train374/validation90/test500/prompt10；train 用于 RL，validation/test 不进入训练，prompt 不用于训练。
- 原始数据未纳入 Git；新会话需准备 MBPP 的平台传输或固定版本下载。参考解和测试适配尚待完成，不能称为已准备好 RL 题库。
- 项目 llm_judge/test_runtime.py 有 Docker 隔离执行实现，可审查复用；其中固定 image digest、输入协议和 CPU/资源限制需要核对。sandbox_service/ 尚无正式服务实现。不要假设 AutoDL 支持嵌套 Docker。
- subprocess 可以作为调用受控沙盒的客户端；单独 subprocess + timeout 不是安全隔离。优先复用现有 Docker 执行器；平台无法隔离时用独立 CPU 后端。
- 先用 mock 奖励完成最小 GRPO 接口 smoke（不冒充真实 RLVR 结果），再用少量真实题与执行奖励跑通。用户目标为正式 GRPO 300–500 optimizer steps，先实测少量步的显存/吞吐再确定最终规模。
- 主实验比较 Binary / Dense。两组从同一 SFT 初始化，除奖励映射外保持题库、测试、prompt、步数与采样等配置一致。不要因闭环优先而虚构提升。
- 奖励可沿用参考计划：Binary=全部测试通过则1；Dense=0.1*语法合法+0.7*通过测试比例+0.2*全部通过。基础设施错误不能当作普通模型零分；最终具体方案在新会话实现并验证。
- SFT adapter 如直接作为可训练 adapter 继续更新，KL reference 的定义必须显式确认。参考计划建议先在平台合并 SFT，然后从此基座创建新的 RL LoRA；不能误将禁用 SFT adapter 后的原始 Base 当作 SFT reference。

## 给新对话的任务

请先读取此交接文件和仓库 docs/复现与开发计划_参考.md，保持当前 SFT 结果不变。接手 Stage 2 RLVR：准备 MBPP 数据与测试接口、选择可用隔离执行后端、实现 GRPO 训练/保存/恢复与奖励日志；先小规模 smoke，再推进300–500步。代码在本地开发并同步GitHub，模型和训练仍在算力平台。目标是最小完整闭环，不继续扩展SFT审核；必要接口和隔离检查应简洁务实。
