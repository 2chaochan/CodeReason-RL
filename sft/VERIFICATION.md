# 本地验证记录

后续平台实测补充（2026-12-02）：AutoDL RTX 4090 已完成 3 步短跑、adapter 重载生成、366 步正式训练与 Base/SFT 对照。实际环境为 Python3.12.3、torch2.5.1+cu124，详细证据见 [本轮记录](../docs/02SFT训练与验证.md) 和 [实验归档](../reports/experiments/sft4090-20261202/README.md)。断点中断后恢复仍没有本轮实测记录。以下保留实现初期的本地验证状态。

2026-12-01：

- `python -m unittest test_data -v`：6 项通过。检查 prompt 屏蔽、EOS 监督、EOS 与 pad 同 ID 时的 padding、长度边界、超长不截断、数据哈希异常。
- `python -m py_compile train.py data_utils.py download_model.py generate.py test_data.py`：通过。
- `python train.py --help`：通过，无需 GPU 即可读取 CLI。
- 真实数据 SHA256 与固定的 2916/153 条一致。
- 在独立的仅 tokenizer 环境使用 transformers 4.57.1、huggingface-hub 0.35.3 和真实 Qwen3 tokenizer 完成全部 3069 条 tokenization；训练最长 409，验证最长 247，1024 长度无排除；EOS=151643。模型 revision 与明细见 local-tokenizer-report.json。
- PyPI 核对 transformers 4.57.1、peft 0.17.1、accelerate 1.10.1、bitsandbytes 0.48.1 均存在。未验证所有 GPU 依赖的联合安装。

本机原有 PyTorch 无法加载 c10.dll，原有 transformers 也存在依赖冲突；未改动该环境。未下载 4B 权重，未执行模型或数据中的代码，未进行 CUDA 模型加载、前后向、FP16 稳定性、checkpoint 恢复或 adapter 重载测试。这些项目需要平台 smoke 与 generation 验证。候选 requirements 不能称为实机验证锁文件。
