# SandboxFusion 本地服务

本项目使用本地 Docker Desktop 部署官方 SandboxFusion 服务，供代码执行与后续判题适配使用。
工程判题默认使用此服务：GRPO 的 `--judge` 默认值为 `sandboxfusion`，
`LocalJudge`、本地 HTTP 判题服务和 Jupyter queue worker 也默认连接此服务。
MBPP 函数调用与 CodeContests 标准输入输出都使用 SandboxFusion 执行，
测试答案比较仍在可信客户端完成。服务故障抛出基础设施异常，不会回退其他后端。

官方资料：
- https://bytedance.github.io/SandboxFusion/docs/docs/get-started/
- https://bytedance.github.io/SandboxFusion/docs/api/run-code-run-code-post/

## 启动与检查

在项目根目录运行 PowerShell：

```powershell
.\scripts\start_sandboxfusion.ps1
python scripts/check_sandboxfusion.py
python scripts/check_rlvr_judge.py
```

当前默认构建 Python 版，官方源码固定到
`469de0845cb7d665bc68044d541aa3aa28c5b30a`。
首次运行会调用 `scripts/build_sandboxfusion_python.py` 下载官方源码并构建镜像。
该版本保留官方 HTTP 服务与 Python runner，增加通过环境变量指定 Python 路径的局部补丁，
使用 Python 3.11，安装 numpy 和服务依赖；不捆绑其他语言运行时、完整科学计算包或内置题库。
调用 `/run_code` 支持 Python 标准输入输出；内置数据集 `/submit` 尚未导入本项目数据。

最初尝试的官方完整多语言镜像压缩层约 9.66 GiB，解压占用明显更大，
因 Docker 数据盘空间不足已主动停止拉取。没有删除用户已有镜像、容器或数据。
脚本将当前本地构建固定到 image ID，并写入 `outputs/sandboxfusion/deployment.json`；
源码版本、压缩包摘要和变更说明保存于 `outputs/sandboxfusion/build.json`。

服务容器：`codereason-sandboxfusion`；转发容器：`codereason-sandboxfusion-gateway`。
接口：`http://127.0.0.1:18080`。
API 文档：`http://127.0.0.1:18080/docs`。
容器配置 2 CPU、2 GiB 内存、256 PID 和日志轮转，绑定仅本机的端口，
使用禁止外部路由的独立 Docker 内部网络，不挂载项目、模型、凭据或 Docker socket。
根文件系统只读，临时目录使用 256 MiB tmpfs，Python 候选进程使用 UID 1000，
配置并发上限4。应用配置不等于每次请求一个独立 Docker 容器；需要与现有一次性容器判题区分。
后续大规模并发需要单独验证请求隔离和资源分配。
Docker Desktop 的内部网络不直接发布主机端口，因此单独使用固定目标 TCP 转发容器，
它同时连接普通桥接网络和内部网络，在主机仅绑定127.0.0.1。
执行候选代码的服务容器只有内部网络，没有默认外网路由。
转发器不执行候选代码，使用非root用户、只读文件系统、全部移除Linux capabilities。

已有同名容器时，启动脚本拒绝覆盖。日常管理：

```powershell
docker start codereason-sandboxfusion
docker start codereason-sandboxfusion-gateway
docker stop codereason-sandboxfusion-gateway
docker stop codereason-sandboxfusion
docker logs --tail 50 codereason-sandboxfusion
```

## Python 标准输入输出调用

```python
import json
from urllib.request import Request, urlopen

payload = {
    "language": "python",
    "code": "a, b = map(int, input().split())\nprint(a + b)",
    "stdin": "3 4\n",
    "run_timeout": 3,
}
request = Request(
    "http://127.0.0.1:18080/run_code",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=30) as response:
    result = json.load(response)
print(result)
```

代码执行成功不代表答案正确；判题还需在可信端将 `run_result.stdout` 与预期输出比较。
HTTP 错误、服务不可用和 `SandboxError` 是基础设施错误，不能直接转为模型的零奖励。
私有测试答案不能传给候选程序。验收脚本覆盖 stdin、函数断言、main 入口、运行异常、
超时与超时后的服务恢复，记录在 `outputs/sandboxfusion/acceptance.json`。

工程完整判题验收另存于 `outputs/sandboxfusion/judge-acceptance/acceptance.json`。
`LocalJudge` 核对代码哈希、运行环境和验收记录；修改代码或服务版本后应重跑该验收。

## 工程调用和后续评测

通过 `SANDBOXFUSION_URL` 设置服务地址，默认 `http://127.0.0.1:18080`；
GRPO 命令也支持 `--sandboxfusion-url`。
旧的一次性 Docker 后端只在明确指定 `--judge docker` 或
`CODEREASON_SANDBOX_BACKEND=docker` 时用于历史复现，不作为自动回退。
切换后使用新的实验目录和基线，不能混用旧判题缓存或续接旧运行身份。

对保存的 CodeContests 答案使用新的后端判题：

```powershell
python scripts/judge_codecontests_profile.py --tasks data/processed/CodeContests-Profile100/profile100.jsonl --generations reports/experiments/codecontests-profile100/generations --output outputs/codecontests-profile100-sandboxfusion-rejudge
```

该命令固定任务、候选文件和运行身份，支持同身份断点继续。
`validate_codecontests_profile.py` 默认将新验证输出到带 SandboxFusion 后缀的新目录，
避免读取历史 Docker 缓存。`grpo.codecontests_profile` 只做推理，其结果交给上述判题命令处理。

## 云端接入

本机 `127.0.0.1` 地址不会自动出现在 GPU 服务器。需要单独建立 SSH 反向隧道：

```powershell
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -R 127.0.0.1:18080:127.0.0.1:18080 -p 31786 root@10.70.251.39
```

保持该窗口和 Docker 运行，然后云端才能访问 `http://127.0.0.1:18080/run_code`。
此步骤需要现有 SSH 登录方式；不要公开绑定沙盒端口。现有 Jupyter 18888 隧道不会自动提供该反向转发。
