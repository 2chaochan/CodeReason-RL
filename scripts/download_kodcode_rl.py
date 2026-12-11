"""Download the pinned author-provided KodCode RL subset (no dataset execution)."""
import hashlib
import json
from pathlib import Path
import time
import requests

REVISION = 'dcf78a8bbba9a613b596ce993c4921a38687dfcc'
SHA256 = 'cd777b078dd700d7e87c2f42ae2cb1d28de91625da92066fffda219eb9193c93'


def main():
    root = Path(__file__).resolve().parents[1] / 'data/raw/KodCode-Light-RL-10K'
    root.mkdir(parents=True, exist_ok=True)
    response = requests.get('https://huggingface.co/api/datasets/KodCode/KodCode-Light-RL-10K/revision/' + REVISION,
                            params={'blobs': 'true'}, timeout=60)
    response.raise_for_status(); metadata = response.json()
    if metadata['sha'] != REVISION: raise ValueError('Unexpected source revision')
    (root / 'source.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf8')
    for name in ('README.md', 'data/train-00000-of-00001.parquet'):
        item = next(x for x in metadata['siblings'] if x['rfilename'] == name)
        expected = SHA256 if name.endswith('.parquet') else None
        path = root / name; path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size == item['size'] and (not expected or hashlib.sha256(path.read_bytes()).hexdigest() == expected):
            continue
        for attempt in range(6):
            try:
                with requests.get(f'https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K/resolve/{REVISION}/{name}',
                                  stream=True, timeout=(30, 60)) as response:
                    response.raise_for_status()
                    partial = path.with_suffix(path.suffix + '.partial')
                    with partial.open('wb') as target:
                        for chunk in response.iter_content(1024**2): target.write(chunk)
                if partial.stat().st_size != item['size'] or (expected and hashlib.sha256(partial.read_bytes()).hexdigest() != expected):
                    raise ValueError('Download size/hash mismatch')
                partial.replace(path); break
            except (requests.RequestException, OSError, ValueError) as error:
                # Signed redirect URLs can contain credentials: never echo them.
                print('Download retry:', type(error).__name__, flush=True)
                if attempt == 5: raise RuntimeError('Pinned source download failed') from None
                time.sleep(2)
    print('Verified pinned KodCode RL source:', REVISION)


if __name__ == '__main__': main()
