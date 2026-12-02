# 本地判题桥接验收

2026-12-02，补充 AutoDL 没有 Docker 时的本地 Docker Desktop 后端。

- `tests/test_grpo_http.py`：6 项认证、回环地址限制、代码版本一致性、任务分发、响应对齐和基础设施错误检查通过。
- [真实 Docker 经 HTTP 判题](http-docker.json)：已知参考解三项通过，错误程序三项失败；Binary/Dense 分别为 1/1 和 0/0.1。使用的是受限 Docker 后端，接口没有在宿主执行候选。
- [更新后随机小模型 GRPO 回归](tiny-smoke.json)：CPU 实际更新、adapter 重载、FP32 merge 和 optimizer/RNG 恢复通过，恢复参数差异为零。奖励仍为 mock，不作为 RLVR 正确率结论。

本次本地验收不宣称已接通用户 GPU 服务器的 SSH 隧道。隧道需要用户在本地终端完成 SSH 登录，随后以云端 `grpo.preflight --judge http` 验收。

操作见 [桌面判题指南](../../../grpo/DESKTOP_JUDGE.md)。原共享 Docker 协议、镜像和奖励映射保持相同，旧参考解证据继续保留。
