"""Install pinned pytest wheels offline in the existing SandboxFusion tmpfs.

No network is enabled in the container and its read-only root is unchanged.
Re-run after container recreation/restart (tmpfs is intentionally transient).
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

PACKAGES = ['pytest==8.3.5', 'pluggy==1.7.0', 'packaging==26.4', 'iniconfig==2.3.1']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--container', default='codereason-sandboxfusion')
    args = p.parse_args()
    folder = Path(__file__).resolve().parents[1] / 'outputs/corex-control/kodcode-pytest-wheels'
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-deps', '--only-binary=:all:',
                    '--dest', str(folder), *PACKAGES], check=True)
    archive = io.BytesIO(); hashes = {}
    with zipfile.ZipFile(archive, 'w') as bundle:
        for package in PACKAGES:
            name, version = package.split('==')
            wheel, = folder.glob(f'{name}-{version}-*.whl')
            hashes[wheel.name] = hashlib.sha256(wheel.read_bytes()).hexdigest()
            with zipfile.ZipFile(wheel) as source:
                for member in source.namelist():
                    if '..' in Path(member).parts or member.startswith('/'): raise ValueError('Invalid wheel path')
                    bundle.writestr(member, source.read(member))
    code = ('import sys,io,zipfile; '
            'zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())).extractall("/tmp/codereason-pytest"); '
            'import compileall; compileall.compile_dir("/tmp/codereason-pytest",quiet=1); '
            'sys.path.insert(0,"/tmp/codereason-pytest"); import pytest; print(pytest.__version__)')
    subprocess.run(['docker', 'exec', '-i', '-u', '0', args.container, 'python3', '-c', code],
                   input=archive.getvalue(), check=True)
    record = {'packages': PACKAGES, 'wheels': hashes, 'container': args.container,
              'installation': '/tmp/codereason-pytest', 'network_in_container': False}
    path = folder.parents[2] / 'reports/experiments/kodcode-rl-pool-v1/pytest-runtime.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + '\n', encoding='utf8', newline='\n')


if __name__ == '__main__': main()
