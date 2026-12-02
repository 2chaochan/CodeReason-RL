"""One bounded SSH request, no listening port and no user-controlled Docker flags."""
import json
import sys
from grpo.common import ROOT, fingerprint, load_data, source_hashes
from grpo.backend import LocalJudge


def main():
    raw = sys.stdin.buffer.read(2 * 1024**2 + 1)
    if len(raw) > 2 * 1024**2:
        raise ValueError("request limit")
    request = json.loads(raw)
    backend = LocalJudge()
    splits, data = load_data(request.get("data_version", "v1"))
    if request["op"] == "health":
        sys.path.insert(0, str(ROOT / "scripts"))
        from check_rlvr_judge import implementation_hashes
        answer = {"runtime": backend.runtime, "implementation_hashes": implementation_hashes(),
                  "grpo_code": source_hashes(), "data": data}
    elif request["op"] == "evaluate":
        items = request["items"]
        if not isinstance(items, list) or not 0 < len(items) <= 128:
            raise ValueError("batch limit")
        tasks = {row["task_id"]: row for rows in splits.values() for row in rows}
        if any(set(item) != {"task_id", "completion"} or not isinstance(item["completion"], str)
               or len(item["completion"].encode()) > 65536 for item in items):
            raise ValueError("request schema")
        results = backend.batch([(i["completion"], tasks[i["task_id"]]) for i in items])
        answer = {"request_sha256": fingerprint(items), "data_version": request.get("data_version", "v1"), "results": results}
    else:
        raise ValueError("unknown operation")
    print(json.dumps(answer, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # No tracebacks containing paths/SSH configuration on the transport channel.
        print(json.dumps({"error": type(exc).__name__}))
        raise SystemExit(1)
