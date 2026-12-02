"""Reject unfair Binary/Dense comparisons and summarize validation selection."""
import argparse
from pathlib import Path
from grpo.common import read_json, write_json


def compare_runs(binary, dense):
    runs = [read_json(Path(p) / "run.json") for p in (binary, dense)]
    ids = [r["identity"].copy() for r in runs]
    if [r.pop("reward") for r in ids] != ["binary", "dense"] or ids[0] != ids[1]:
        raise ValueError("Runs differ beyond reward mapping; cannot call this a controlled comparison")
    return {name: read_json(Path(path) / "metrics.json") for name, path in (("binary", binary), ("dense", dense))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--dense", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, compare_runs(args.binary, args.dense))


if __name__ == "__main__":
    main()
