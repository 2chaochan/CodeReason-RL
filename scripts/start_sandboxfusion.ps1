param(
    [string]$Image = 'codereason/sandboxfusion:python-469de0845cb7',
    [int]$Port = 18080,
    [switch]$SkipPull
)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path $PSScriptRoot -Parent
$taskOutput = Join-Path $taskRoot 'outputs/sandboxfusion'
New-Item -ItemType Directory -Force -Path $taskOutput | Out-Null
if ($Image -eq 'codereason/sandboxfusion:python-469de0845cb7') {
    docker image inspect $Image *> $null
    if ($LASTEXITCODE -ne 0) {
        python (Join-Path $PSScriptRoot 'build_sandboxfusion_python.py')
        if ($LASTEXITCODE -ne 0) { throw 'Python SandboxFusion image build failed' }
    }
} elseif (-not $SkipPull) {
    docker pull $Image
    if ($LASTEXITCODE -ne 0) { throw 'SandboxFusion image pull failed' }
}
$taskImageInfo = docker image inspect $Image | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'SandboxFusion image unavailable' }
$taskDigest = $taskImageInfo[0].RepoDigests | Select-Object -First 1
$taskCommand = @('bash','-lc','make run HOST=0.0.0.0 PORT=8080')
$taskExtra = @()
if ($taskImageInfo[0].Config.Labels.'org.codereason.variant' -eq 'python-only') {
    $taskDigest = $taskImageInfo[0].Id
    $taskCommand = @()
    $taskExtra = @('--read-only','--tmpfs','/tmp:rw,nosuid,size=256m')
}
if (-not $taskDigest) { throw 'Image has no immutable registry digest or verified local build identity' }
docker network inspect codereason-sandboxfusion *> $null
if ($LASTEXITCODE -ne 0) {
    docker network create --internal codereason-sandboxfusion
    if ($LASTEXITCODE -ne 0) { throw 'Network creation failed' }
}
docker container inspect codereason-sandboxfusion *> $null
if ($LASTEXITCODE -eq 0) { throw 'Container already exists; inspect it before changing an existing deployment' }
docker run -d --name codereason-sandboxfusion --restart unless-stopped `
    --label org.codereason.role=sandboxfusion `
    --network codereason-sandboxfusion `
    --cpus 2 --memory 2g --memory-swap 2g --pids-limit 256 `
    --security-opt no-new-privileges --cap-drop NET_RAW `
    --log-opt max-size=10m --log-opt max-file=2 `
    @taskExtra $taskDigest @taskCommand
if ($LASTEXITCODE -ne 0) { throw 'SandboxFusion container launch failed' }
$taskRelay = @'
import socket,socketserver,select
class Relay(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.create_connection(('codereason-sandboxfusion',8080),timeout=10) as upstream:
            peers=[self.request,upstream]
            while True:
                ready,_,_=select.select(peers,[],[],60)
                if not ready:return
                for source in ready:
                    chunk=source.recv(65536)
                    if not chunk:return
                    (upstream if source is self.request else self.request).sendall(chunk)
class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address=True
    daemon_threads=True
Server(('0.0.0.0',8080),Relay).serve_forever()
'@
$taskProxyImage = 'registry-1.docker.io/library/python@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534'
docker run -d --name codereason-sandboxfusion-gateway --restart unless-stopped `
    --label org.codereason.role=sandboxfusion-gateway --network bridge `
    -p "127.0.0.1:${Port}:8080" --cpus 0.5 --memory 64m --pids-limit 64 `
    --read-only --user 65534:65534 --cap-drop ALL --security-opt no-new-privileges `
    --log-opt max-size=5m --log-opt max-file=2 `
    $taskProxyImage python -I -B -u -c $taskRelay
if ($LASTEXITCODE -ne 0) { throw 'SandboxFusion loopback gateway launch failed' }
docker network connect codereason-sandboxfusion codereason-sandboxfusion-gateway
if ($LASTEXITCODE -ne 0) { throw 'Gateway internal network connection failed' }
@{ image=$taskDigest; image_id=$taskImageInfo[0].Id; url="http://127.0.0.1:$Port"; container='codereason-sandboxfusion'; gateway='codereason-sandboxfusion-gateway' } |
    ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $taskOutput 'deployment.json')
Write-Output "SandboxFusion started at http://127.0.0.1:$Port; run python scripts/check_sandboxfusion.py"
