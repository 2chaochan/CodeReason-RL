# RLVR 判题后端

当前使用 `src/codereason/sandbox/client.py` 的本地 Docker 客户端，每测试独立容器。没有运行 HTTP 服务，没有开放 Docker socket 或端口。

- 入口与奖励：见 `docs/04判题系统与奖励.md`。
- 实际环境验收：`python scripts/check_rlvr_judge.py`。
- 参考解验证：`python scripts/validate_mbpp_grpo.py --run-dir <new_run_directory>`。
- 固定配置：`configs/rlvr_judge.json`。

如果 AutoDL 无法运行受控 Docker，需要在独立 CPU 主机实现授权访问的服务适配。请求只允许已固定协议的题目/候选参数，不能提供任意 Docker 选项、镜像、挂载或命令；可信侧保管测试与预期值。当前没有宣称远程适配已完成。
