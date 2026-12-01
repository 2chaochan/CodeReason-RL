# CodeReason-RL

代码推理模型后训练项目。当前阶段仅建立工程目录并保存原始数据，不包含训练、判题或评估实现。

## 目录

- `docs/`：附件工作流参考，不代表已实施或全部采纳。
- `configs/`：后续配置。
- `data/raw/`：固定 revision 的原始数据及上游说明文件。
- `data/manifests/`：来源、revision、大小、SHA256 与数据核验记录。
- `data/processed/`、`data/reports/`：后续处理结果和报告。
- `src/codereason/`、`scripts/`、`tests/`：预留空目录。
- `sandbox_service/`：后续隔离执行服务。
- `models/`、`outputs/`：后续模型与实验产物。
- `reports/figures/`、`reports/tables/`：后续实验报告。

原始数据未清洗、未重新划分，下载不代表可直接投入训练。MBPP full 的 train 用于后续 RLVR，validation 留作验证，test 留作最终评估；prompt 不用于训练。HumanEval 仅用于评估。CodeContests 为可选扩展，尚未进行 Python 题筛选。

详细下载与核验信息见 `data/manifests/`。当前未下载模型、未安装训练依赖、未启动训练。

## Git 同步约定

仓库：https://github.com/2chaochan/CodeReason-RL

代码、配置、文档、测试、`data/processed/` 中的清洗数据，以及 `data/manifests/`、`data/reports/` 中的版本和清洗记录随 Git 更新。当前清洗尚未开始，processed 只有目录占位文件。

`data/raw/` 原始数据、`models/` 模型权重、`outputs/` 实验产物、缓存和凭据不提交。后续各阶段的模型权重均保存在仓库外或被忽略的目录内。小型实验汇总表和图可放在 `reports/` 并提交。

在项目目录中同步后续改动：

```bash
git status
git add src scripts configs tests sandbox_service data/processed data/manifests data/reports docs reports README.md .gitignore
git diff --cached --stat
git commit -m "Describe the completed change"
git push origin main
```

提交清洗数据时，同时记录来源 revision、原始 task_id、清洗规则版本、seed、划分及剔除统计。保留上游许可与来源说明。单文件接近或超过 GitHub 普通 Git 的大小限制时，先采用合理分片或配置 Git LFS，并核对数据存储额度。
