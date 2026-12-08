"""Fixed judge protocol, locally or via an authenticated SSH CPU backend."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from urllib.error import URLError

from grpo.common import ROOT, fingerprint, load_data, read_json, source_hashes
from codereason.sandbox.client import DockerSandbox, InfrastructureError, Limits
from codereason.sandbox.factory import function_sandbox,engine
from codereason.sandbox.judge import evaluate


def options(parser):
    parser.add_argument("--data-version", choices=("v1", "v2", "v3", "v4", "v5"), default="v1",
                        help="Explicit frozen curriculum; v1 is retained for prior experiments")
    parser.add_argument("--judge", choices=("sandboxfusion", "docker", "ssh", "http", "relay"), default="sandboxfusion")
    parser.add_argument("--sandboxfusion-url", default=None, help="Loopback SandboxFusion URL; defaults to SANDBOXFUSION_URL or port 18080")
    parser.add_argument("--relay-dir", type=Path, help="Private Jupyter request/response queue directory")
    parser.add_argument("--ssh-target", help="SSH config alias; existing host key and key-based login required")
    parser.add_argument("--ssh-repo", help="Absolute Linux repo path on CPU host")
    parser.add_argument("--ssh-python", default="python3")
    parser.add_argument("--http-url", default="http://127.0.0.1:18765", help="Loopback endpoint reached through an SSH reverse tunnel")
    parser.add_argument("--judge-token-file", type=Path, help="Bearer token file; never put the token itself in command arguments")


class LocalJudge:
    def __init__(self, require_acceptance=True, execution_backend=None, url=None):
        config = read_json(ROOT / "configs/rlvr_judge.json")
        self.config = config
        selected=engine(execution_backend)
        self.sandbox = function_sandbox(Limits(**config["limits"]),selected,url)
        self.runtime = self.sandbox.preflight()
        if require_acceptance:
            sys.path.insert(0, str(ROOT / "scripts"))
            from check_rlvr_judge import implementation_hashes
            path=ROOT / ("outputs/grpo-judge-acceptance/acceptance.json" if selected=='docker' else "outputs/sandboxfusion/judge-acceptance/acceptance.json")
            if not path.exists():raise InfrastructureError('Run python scripts/check_rlvr_judge.py --output-dir '+str(path.parent))
            acceptance = read_json(path)
            if (not acceptance["passed"] or acceptance["implementation_hashes"] != implementation_hashes()
                    or acceptance["runtime"] != self.runtime):
                raise InfrastructureError("Judge acceptance differs; rerun scripts/check_rlvr_judge.py for this backend")
        self.identity = {"kind": selected, "runtime": self.runtime,
                         "policy": fingerprint(config)}

    def batch(self, requests):
        def one(request):
            completion, task = request
            for attempt in range(self.config["infrastructure_attempts"]):
                try:
                    return evaluate(completion, task, self.sandbox)
                except InfrastructureError:
                    if attempt + 1 == self.config["infrastructure_attempts"]:
                        raise
        with ThreadPoolExecutor(max_workers=self.config["workers"]) as pool:
            return list(pool.map(one, requests))


class SSHJudge:
    def __init__(self, target, repo, python, data_version="v1"):
        self.data_version = data_version
        if not target or not re.fullmatch(r"[A-Za-z0-9_.@-]+", target) or target.startswith("-"):
            raise ValueError("Use an SSH config alias or user@host, not shell text")
        if not repo or not repo.startswith("/") or not python or python.startswith("-"):
            raise ValueError("Specify absolute remote repo and trusted Python command")
        command = "cd " + shlex.quote(repo) + " && " + shlex.join([python, "-m", "grpo.judge_worker"])
        self.command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", target, command]
        health = self.rpc({"op": "health", "data_version": data_version}, 60)
        rows, data = load_data(data_version)
        del rows
        sys.path.insert(0, str(ROOT / "scripts"))
        from check_rlvr_judge import implementation_hashes
        if (health["implementation_hashes"] != implementation_hashes() or health["data"] != data
                or health["grpo_code"] != source_hashes()):
            raise InfrastructureError("Remote judge code/data differs; pull the same Git commit")
        self.identity = {"kind": "ssh", "target": target, **health}

    def rpc(self, request, timeout):
        try:
            result = subprocess.run(self.command, input=json.dumps(request, ensure_ascii=True),
                                    capture_output=True, text=True, timeout=timeout, check=True)
            reply = json.loads(result.stdout)
            if reply.get("error"):
                raise InfrastructureError("Remote judge: " + reply["error"])
            return reply
        except (OSError, ValueError, subprocess.SubprocessError):
            raise InfrastructureError("SSH judge unavailable/invalid response; no reward assigned") from None

    def batch(self, requests):
        items = [{"task_id": task["task_id"], "completion": code} for code, task in requests]
        reply = self.rpc({"op": "evaluate", "items": items, "data_version": self.data_version}, 60 + len(items) * 100)
        if (reply.get("data_version") != self.data_version or reply["request_sha256"] != fingerprint(items)
                or len(reply["results"]) != len(items)):
            raise InfrastructureError("Remote response alignment mismatch")
        for item, result in zip(items, reply["results"]):
            if item["task_id"] != result["task_id"]:
                raise InfrastructureError("Remote task alignment mismatch")
        return reply["results"]


def create_backend(args):
    if args.judge == "sandboxfusion":
        return LocalJudge(url=getattr(args,'sandboxfusion_url',None),execution_backend='sandboxfusion')
    if args.judge == "docker":
        return LocalJudge(execution_backend='docker')
    if args.judge == "ssh":
        return SSHJudge(args.ssh_target, args.ssh_repo, args.ssh_python, args.data_version)
    if args.judge == "relay":
        from grpo.relay import QueueJudge
        return QueueJudge(args.relay_dir,args.data_version)
    return HTTPJudge(args.http_url, args.judge_token_file, args.data_version)


class HTTPJudge:
    """Authenticated loopback-only HTTP, intended for an SSH reverse tunnel."""
    def __init__(self, url, token_file, data_version="v1"):
        self.data_version = data_version
        parsed = urlsplit(url)
        if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.username
                or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/")):
            raise ValueError("Judge URL must be a plain loopback HTTP endpoint; use the SSH tunnel")
        if token_file is None:
            raise ValueError("--judge-token-file is required")
        self.url = url.rstrip("/")
        self.token = Path(token_file).read_text(encoding="utf-8").strip()
        if len(self.token) < 32 or any(c.isspace() for c in self.token):
            raise ValueError("Invalid judge token file")
        health = self.rpc("/health", None, 30)
        _, data = load_data(data_version)
        sys.path.insert(0, str(ROOT / "scripts"))
        from check_rlvr_judge import implementation_hashes
        selected_data = health.get("datasets", {"v1": health.get("data")}).get(data_version)
        if (health["implementation_hashes"] != implementation_hashes() or selected_data != data
                or health["grpo_code"] != source_hashes()):
            raise InfrastructureError("Desktop and GPU judge code/data differ; git pull the same commit")
        self.identity = {"kind": "http-over-ssh", "url": self.url, **health,
                         "data_version": data_version, "data": selected_data}

    def rpc(self, path, payload, timeout):
        body = json.dumps(payload, ensure_ascii=True).encode() if payload is not None else None
        request = Request(self.url + path, data=body,
                          headers={"Authorization": "Bearer " + self.token, "Content-Type": "application/json"})
        try:
            # Loopback requests must not be redirected through HTTP proxy environment variables.
            from urllib.request import ProxyHandler, build_opener
            opener = build_opener(ProxyHandler({}))
            with opener.open(request, timeout=timeout) as response:
                raw = response.read(8 * 1024**2 + 1)
            if len(raw) > 8 * 1024**2:
                raise ValueError("response size limit")
            reply = json.loads(raw)
            if not isinstance(reply, dict) or reply.get("error"):
                raise ValueError("judge returned an error")
            return reply
        except (OSError, ValueError, URLError, TimeoutError):
            raise InfrastructureError("Desktop judge/tunnel unavailable or invalid response; no reward assigned") from None

    def batch(self, requests):
        if len(requests)>128:
            return [r for start in range(0,len(requests),128) for r in self.batch(requests[start:start+128])]
        items = [{"task_id": task["task_id"], "completion": code} for code, task in requests]
        reply = self.rpc("/evaluate", {"items": items, "data_version": self.data_version}, 60 + len(items) * 100)
        try:
            if (reply.get("data_version") != self.data_version or reply["request_sha256"] != fingerprint(items)
                    or len(reply["results"]) != len(items)):
                raise ValueError("batch mismatch")
            if any(result["task_id"] != item["task_id"] for result, item in zip(reply["results"], items)):
                raise ValueError("task mismatch")
        except (ValueError, KeyError, TypeError):
            raise InfrastructureError("Desktop response alignment mismatch") from None
        return reply["results"]
