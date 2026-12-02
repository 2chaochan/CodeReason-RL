# AutoDL GPU + 本地 Docker 判题

当 GPU 实例没有 Docker 时，GPU 继续做生成和参数更新，本地电脑执行原来已验收的 Docker 判题。通过 SSH 反向隧道将 GPU 的 `127.0.0.1:18765` 接到电脑的 `127.0.0.1:8765`，两个端点均只监听回环地址，不设置公网监听或防火墙入站规则。

AutoDL 官方说明[容器实例内不支持 Docker](https://api.autodl.com/docs/env/)，本方案不在 GPU 容器里尝试安装嵌套 Docker。

## 本地电脑终端

保持 Docker Desktop 启动，在仓库根目录运行：

```powershell
python -m grpo.connect_local --remote-host YOUR_AUTODL_SSH_HOST --remote-port YOUR_SSH_PORT
```

将两个占位符替换成 AutoDL 控制台 SSH 命令中的主机和端口。默认用户名 root。工具会：

1. 复用或启动后台本地判题服务，检查现有 Docker 验收、源码和题库。
2. 在 `outputs/desktop-judge/token` 创建随机认证凭据，通过 SSH 标准输入发送到 GPU 的 `/root/autodl-tmp/outputs/grpo/desktop-judge-token`，权限设为 600；凭据不输出到聊天、命令参数或 Git。
3. 建立 SSH 反向隧道。首次连接时核对主机指纹，按 OpenSSH 提示输入登录密码；上传与隧道可能分别提示一次密码。密码由 SSH 终端读取，程序不保存密码。

显示正在建立 tunnel 后，SSH 没有继续打印内容通常是在保持连接；用下面的云端 preflight 验证是否真正接通。保持本地终端、Docker Desktop 和电脑网络运行，避免电脑休眠。Ctrl+C 会结束隧道；本地判题服务仍在后台，其日志与 PID 位于 `outputs/desktop-judge/`。

不连接云端、仅测试本机服务时可运行 `python -m grpo.connect_local --start-only`。若服务因代码更新而不匹配，需要先停止该工具创建的旧服务后重启。

## GPU 终端

本地连接工具保持运行，同时在 AutoDL 终端执行：

```bash
cd /root/autodl-tmp/codereason-grpo
git pull --ff-only origin main
source /root/autodl-tmp/grpo-env/bin/activate
export CUDA_VISIBLE_DEVICES=0

GRPO_JUDGE_ARGS=(--judge http --http-url http://127.0.0.1:18765 \
  --judge-token-file /root/autodl-tmp/outputs/grpo/desktop-judge-token)

python -m grpo.preflight \
  --model /root/autodl-tmp/models/Qwen3-4B-SFT-GRPO \
  --output /root/autodl-tmp/outputs/grpo/preflight-desktop.json \
  "${GRPO_JUDGE_ARGS[@]}"
```

这一步必须成功，随后才运行真实 smoke：

```bash
python -u -m grpo.train \
  --model /root/autodl-tmp/models/Qwen3-4B-SFT-GRPO \
  --stage smoke --reward dense \
  --output /root/autodl-tmp/outputs/grpo/dense-smoke \
  "${GRPO_JUDGE_ARGS[@]}"
```

若以前已有同名运行，选择新的 output 路径，不能覆盖或删除现有结果来冒充首次运行。`mock` 不连接判题服务；`smoke`、基线、pilot、full 都使用上面的同一 `GRPO_JUDGE_ARGS`。

真实 smoke 后，按 [GRPO 主指南](README.md)建立 SFT 完整基线、运行 Dense/Binary pilot 和正式训练。把主指南中的 `GRPO_JUDGE_ARGS` 改为此处的 HTTP 参数即可，不需要重新合并已经验证的 SFT，也不需要重跑整套参考解验证。

## 信任边界和故障

请求只包含已知 task_id 和模型 completion，本地服务从自己核对过哈希的题库取测试；不能由云端请求指定任意 Docker 参数、镜像或宿主命令。候选仍按原协议逐测试进入独立的非 root、禁网、资源受限容器，返回值由可信比较器判分。

两端检查共享判题实现、GRPO 源码与数据哈希。认证失败、网络断开、请求/响应错位或 Docker 故障均会抛出基础设施错误并中止训练，不返回伪造零分。隧道与本地服务需贯穿基线和真实训练运行。

这不是公网 HTTP 服务。客户端只接受 `http://127.0.0.1:PORT`，不使用系统 HTTP proxy；认证值从文件读取。SSH 禁止端口转发或认证失败时会直接退出，需要依据具体错误处理，不跳过 SSH 主机密钥校验。
