"""Download one pinned model snapshot and record its resolved revision."""
import argparse
import json
from pathlib import Path


def main():
    from huggingface_hub import HfApi, snapshot_download
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="../models/Qwen3-4B-Base")
    parser.add_argument("--revision", default="906bfd4b4dc7f14ee4320094d8b41684abff8539")
    args = parser.parse_args()
    target = Path(args.output).resolve()
    metadata = target / "download_manifest.json"
    if metadata.exists():
        previous = json.loads(metadata.read_text(encoding="utf-8"))
        revision = previous["revision"] if args.revision == "main" else args.revision
    else:
        revision = args.revision
    repo = "Qwen/Qwen3-4B-Base"
    sha = HfApi().model_info(repo, revision=revision).sha
    if metadata.exists() and previous["revision"] != sha:
        raise ValueError("Use a new output directory for a different model revision")
    snapshot_download(repo, revision=sha, local_dir=target,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "README.md", "LICENSE*"])
    metadata.write_text(json.dumps({"repo": repo, "revision": sha}, indent=2) + "\n", encoding="utf-8")
    print(f"Downloaded {repo}@{sha} to {target}")


if __name__ == "__main__":
    main()
