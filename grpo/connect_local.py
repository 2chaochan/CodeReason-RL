"""Start the desktop judge and connect an SSH reverse tunnel to the GPU server.

Run this on the user's PC, not on AutoDL. SSH passwords stay in the terminal.
"""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess
import sys
import time
from urllib.request import Request, ProxyHandler, build_opener

from grpo.common import ROOT, source_hashes, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-host")
    parser.add_argument("--remote-port", type=int, default=22)
    parser.add_argument("--remote-user", default="root")
    parser.add_argument("--local-port", type=int, default=8765)
    parser.add_argument("--forward-port", type=int, default=18765)
    parser.add_argument("--start-only", action="store_true", help="Start local judge only; no SSH or token transfer")
    args = parser.parse_args()
    for value in (args.remote_port, args.local_port, args.forward_port):
        if not 1 <= value <= 65535:
            parser.error("port out of range")
    if not args.start_only and (
            not args.remote_host or not re.fullmatch(r"[A-Za-z0-9.-]+", args.remote_host)
            or args.remote_host.startswith("-") or not re.fullmatch(r"[A-Za-z0-9_-]+", args.remote_user)):
        parser.error("provide a plain --remote-host and --remote-user")
    directory = ROOT / "outputs/desktop-judge"
    directory.mkdir(parents=True, exist_ok=True)
    token_file = directory / "token"
    if not token_file.exists():
        with os.fdopen(os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
            stream.write(secrets.token_urlsafe(32) + "\n")
    token = token_file.read_text(encoding="utf-8").strip()
    request = Request(f"http://127.0.0.1:{args.local_port}/health", headers={"Authorization": "Bearer " + token})
    opener = build_opener(ProxyHandler({}))
    def health():
        with opener.open(request, timeout=2) as response:
            info = json.load(response)
        if info["grpo_code"] != source_hashes():
            raise RuntimeError("Existing desktop service has different code; restart that service before connecting")
        return info
    try:
        health()
    except OSError:
        log = (directory / "server.log").open("ab")
        settings = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        process = subprocess.Popen([sys.executable, "-m", "grpo.local_judge", "--port", str(args.local_port),
                                    "--token-file", str(token_file)], cwd=ROOT, stdout=log, stderr=log,
                                   stdin=subprocess.DEVNULL, **settings)
        log.close()
        write_json(directory / "process.json", {"pid": process.pid, "local_port": args.local_port})
        deadline = time.monotonic() + 30
        while True:
            try:
                health()
                break
            except OSError:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Desktop judge did not start; see {directory / 'server.log'}") from None
                time.sleep(.2)
    print(f"Desktop judge ready on 127.0.0.1:{args.local_port}; token is not printed", flush=True)
    if args.start_only:
        return
    target = args.remote_user + "@" + args.remote_host
    remote_token = "/root/autodl-tmp/outputs/grpo/desktop-judge-token"
    ssh = ["ssh", "-p", str(args.remote_port), "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3"]
    # The user confirms a new host key and enters passwords directly into OpenSSH.
    # Secret bytes go over stdin, never the process command line or the chat.
    upload = ("mkdir -p /root/autodl-tmp/outputs/grpo && umask 077 && cat > "
              + shlex.quote(remote_token) + " && chmod 600 " + shlex.quote(remote_token))
    print("Uploading judge credential over SSH. Confirm the host key and enter the SSH password if prompted.", flush=True)
    subprocess.run(ssh + ["-o", "StrictHostKeyChecking=ask", target, upload], input=(token + "\n").encode(), check=True)
    print("Opening reverse tunnel. Keep this terminal and Docker Desktop running; use the GPU terminal for training.", flush=True)
    command = ssh + ["-o", "StrictHostKeyChecking=yes", "-o", "ExitOnForwardFailure=yes", "-N", "-T",
                     "-R", f"127.0.0.1:{args.forward_port}:127.0.0.1:{args.local_port}", target]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
