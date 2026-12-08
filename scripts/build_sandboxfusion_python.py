"""Fetch pinned official source and build a Python-only SandboxFusion image."""
import hashlib,io,json,subprocess,tarfile,urllib.request
from pathlib import Path
REV='469de0845cb7d665bc68044d541aa3aa28c5b30a'
BASE='registry-1.docker.io/library/python@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534'
ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'outputs/sandboxfusion';out.mkdir(parents=True,exist_ok=True)
    archive=out/'source.tar.gz';source=out/'source'/('SandboxFusion-'+REV)
    if not archive.exists():
        with urllib.request.urlopen('https://codeload.github.com/bytedance/SandboxFusion/tar.gz/'+REV,timeout=120) as r:archive.write_bytes(r.read())
    if not source.exists():
        with tarfile.open(archive) as t:t.extractall(out/'source',filter='data')
    # Minimal explicit local patch: use configured interpreter without Conda.
    major=source/'sandbox/runners/major.py';text=major.read_text(encoding='utf8')
    original='def get_python_rt_env(env_name: str):\n'
    patch=original+"    if os.environ.get('SANDBOX_PYTHON_PATH'):\n        return {'PATH': os.environ['SANDBOX_PYTHON_PATH']}\n"
    if 'SANDBOX_PYTHON_PATH' not in text:
        assert text.count(original)==1;major.write_text(text.replace(original,patch),encoding='utf8')
    config='''dataset:
  database:
    backend:
      type: none
    cache:
      path: memory
      sources: []
  max_runner_concurrency: 4
  default_dataset_table: code_eval_${dataset_id}
  registry: []
sandbox:
  isolation: none
  set_uid: 1000
  cleanup_process: false
  restore_bash: false
  max_concurrency: 4
common:
  logging_color: false
'''
    (source/'sandbox/configs/codereason.yaml').write_text(config,encoding='utf8')
    (source/'Dockerfile.codereason').write_text(f'''FROM {BASE}
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SANDBOX_CONFIG=codereason SANDBOX_PYTHON_PATH=/usr/local/bin:/usr/bin:/bin
RUN pip install --no-cache-dir --index-url https://mirrors.aliyun.com/pypi/simple "pydantic==2.6.4" "fastapi==0.103.2" "uvicorn==0.25.0" "structlog==23.3.0" "psutil==5.9.8" "aiofiles==23.2.1" "aiohttp==3.9.5" "tenacity==8.4.2" "databases[aiomysql,aiosqlite]==0.9.0" "transformers==4.44.2" "numpy==1.26.4" "pyyaml==6.0.2"
COPY sandbox /app/sandbox
RUN mkdir -p /app/docs/build/playground && cp /app/sandbox/pages/sandbox.html /app/docs/build/playground/sandbox.html && cp /app/sandbox/pages/index.html /app/docs/build/index.html
LABEL org.opencontainers.image.source="https://github.com/bytedance/SandboxFusion" org.opencontainers.image.revision="{REV}" org.codereason.variant="python-only"
CMD ["uvicorn","sandbox.server.server:app","--host","0.0.0.0","--port","8080"]
''',encoding='utf8')
    subprocess.run(['docker','build','--provenance=false','-f',str(source/'Dockerfile.codereason'),'-t','codereason/sandboxfusion:python-'+REV[:12],str(source)],check=True)
    write={'revision':REV,'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'variant':'Python-only official server with interpreter path override; no bundled dataset tables/multilanguage runtimes','base':BASE}
    (out/'build.json').write_text(json.dumps(write,indent=2),encoding='utf8')
if __name__=='__main__':main()
