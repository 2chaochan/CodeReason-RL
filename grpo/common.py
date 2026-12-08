"""Shared bookkeeping; heavyweight training libraries are imported lazily."""
from contextlib import contextmanager
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
BASE_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
SFT_SHA256 = "f10cece7ead4dfc2bf645f08806b5a586388fcd283f85bc15adaf5368c325bae"
PINNED = {"transformers": "4.57.1", "trl": "0.28.0", "peft": "0.17.1", "accelerate": "1.10.1"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def append_json(path, value):
    with Path(path).open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def fresh_directory(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def source_hashes():
    paths = sorted((ROOT / "grpo").glob("*.py"))
    paths += sorted((ROOT / "src/codereason/sandbox").glob("*.py"))
    paths += sorted((ROOT / "src/codereason/rewards").glob("*.py"))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def environment(require_cuda=True, strict=True):
    import torch
    packages = {}
    for name in (*PINNED, "torch", "datasets", "safetensors", "tokenizers"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "missing"
    if strict and any(packages[k] != v for k, v in PINNED.items()):
        raise RuntimeError(f"Use the independent grpo environment: {packages}")
    if require_cuda and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Requires exactly one visible CUDA GPU; set CUDA_VISIBLE_DEVICES=0")
    if require_cuda and tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 6):
        raise RuntimeError("torch>=2.6 required for Transformers optimizer/RNG checkpoint reload")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        commit = "unknown"
    return {"python": platform.python_version(), "packages": packages, "git_commit": commit,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() and torch.cuda.device_count()>0 else None}


DATA_VERSIONS = {"v1": ("mbpp_grpo.verified.json", "MBPP-GRPO-Verified"),
                 "v2": ("mbpp_grpo.v2.json", "MBPP-GRPO-v2"),
                 "v3": ("mbpp_grpo.v3.json", "MBPP-GRPO-v3"),
                 "v4": ("mbpp_grpo.v4.json", "MBPP-GRPO-v4"),
                 "v5": ("mbpp374-middle", "MBPP374-Middle")}


def training_schedule(rows):
    """Integer-weighted slots; task lookup remains unique, groups stay intact."""
    result = []
    for row in rows:
        weight = row.get("sampling_weight", 1)
        if type(weight) is not int or not 1 <= weight <= 8:
            raise ValueError("Invalid training sampling weight")
        result.extend({"prompt": row["prompt"], "task_id": row["task_id"]} for _ in range(weight))
    return result


def load_data(data_version="v1"):
    if data_version=='v5':
        from grpo.mbpp374_data import load_middle
        return load_middle()
    if data_version not in DATA_VERSIONS:
        raise ValueError("Unknown data version")
    name, directory = DATA_VERSIONS[data_version]
    manifest_path = ROOT / "data/manifests" / name
    manifest = read_json(manifest_path)
    if not manifest["ready_for_training"]:
        raise ValueError("Reference validation incomplete")
    outputs = {}
    for split in ("train", "validation"):
        relative = f"data/processed/{directory}/{split}.jsonl"
        artifact = next(item for item in manifest["artifacts"] if item["path"] == relative)
        path = ROOT / relative
        if digest(path) != artifact["sha256"]:
            raise ValueError(f"Verified data SHA256 mismatch: {split}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if len(rows) != manifest["counts"][split] or len({r["task_id"] for r in rows}) != len(rows):
            raise ValueError("Wrong split count/duplicate identifiers")
        expected_status = ("inherited_verified_training_tests" if data_version in ("v3","v4") and split == "train"
                           else "all_training_tests_passed" if data_version == "v2" and split == "train" else "all_original_tests_passed")
        expected_fingerprint = (manifest["validation_reference_fingerprint"]
                                if data_version in ("v2","v3","v4") and split == "validation" else manifest["fingerprint"])
        for row in rows:
            if (not row["ready_for_training"] or row["reference_validation"] != expected_status
                    or row["split"] != split or row["reference_validation_fingerprint"] != expected_fingerprint):
                raise ValueError("Unverified or wrong-split record")
        outputs[split] = rows
    if data_version in ("v2","v3","v4"):
        if len(training_schedule(outputs["train"])) != manifest["sampling_slots"]:
            raise ValueError("Wrong weighted schedule size")
        expected_validation = (manifest["binding"]["validation_fingerprint"] if data_version in ("v3","v4")
                               else manifest["binding"]["parent"]["split_hashes"]["validation"])
        if fingerprint(outputs["validation"]) != expected_validation:
            raise ValueError("V2 validation must remain identical to frozen v1")
    if data_version == "v3":
        binding=manifest["binding"]
        if fingerprint(binding)!=manifest["fingerprint"] or {r["task_id"] for r in outputs["train"]}!=set(binding["selected_task_ids"]):
            raise ValueError("V3 selection binding differs")
        parents={r["task_id"]:r for r in load_data("v1")[0]["train"]}
        parents.update({r["task_id"]:r for r in load_data("v2")[0]["train"]})
        for row in outputs["train"]:
            parent=parents[row["task_id"]];k=row["sft_profile_successes"]
            if (type(k) is not int or not 1<=k<=7 or row["sampling_weight"]!=1 or row["dataset_version"]!="v3"
                    or row["task_id"]=="mbpp_train_743" or row["parent_record_sha256"]!=fingerprint(parent)
                    or binding["parent_records"][row["task_id"]]!=fingerprint(parent)
                    or any(row[key]!=parent[key] for key in ("prompt","tests","reference_code"))
                    or row["curriculum_stratum"]!=("Hard" if k<=2 else "Medium" if k<=5 else "Easy")):
                raise ValueError("V3 must preserve verified parent and middle-only uniform selection")
    if data_version == "v4":
        from grpo.profile_train import load_pool
        parent_rows,pool=load_pool();parents={r["task_id"]:r for r in parent_rows if r["task_id"] not in pool["quarantined"]}
        binding=manifest["binding"]
        if (fingerprint(binding)!=manifest["fingerprint"] or binding["parent_pool"]!=pool
                or {r["task_id"] for r in outputs["train"]}!=set(parents)
                or set(binding["selected_task_ids"])!=set(parents)):
            raise ValueError("V4 must include the complete usable parent training pool")
        for row in outputs["train"]:
            parent=parents[row["task_id"]]
            if (row["sampling_weight"]!=1 or row["dataset_version"]!="v4" or row["curriculum_stratum"]!="full_pool"
                or row["parent_record_sha256"]!=fingerprint(parent) or binding["parent_records"][row["task_id"]]!=fingerprint(parent)
                or any(row[k]!=parent[k] for k in ("prompt","tests","reference_code"))):
                raise ValueError("V4 parent code/tests or uniform schedule changed")
    return outputs, {"manifest_sha256": digest(manifest_path), "reference_fingerprint": manifest["fingerprint"],
                     "split_hashes": {s: fingerprint(r) for s, r in outputs.items()}}


def load_config(path):
    cfg = read_json(path)
    required = {"dtype", "learning_rate", "max_steps", "pilot_steps", "batch_size", "gradient_accumulation_steps",
                "generation_batch_size", "num_generations", "max_completion_length", "max_prompt_tokens",
                "temperature", "top_p", "beta", "lora_r", "lora_alpha", "save_steps", "eval_steps", "seed"}
    if set(cfg) != required:
        raise ValueError(f"Unknown/missing config keys: {set(cfg) ^ required}")
    integers = required - {"dtype", "learning_rate", "temperature", "top_p", "beta"}
    import math
    for key in required - {"dtype"}:
        if type(cfg[key]) not in (int, float) or not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"Invalid {key}")
    if any(type(cfg[k]) is not int or (cfg[k] == 0 and k != "seed") for k in integers):
        raise ValueError("Expected positive integer configuration (seed may be zero)")
    if cfg["dtype"] not in ("bf16", "fp16") or not 0 < cfg["top_p"] <= 1 or cfg["temperature"] <= 0 or cfg["learning_rate"] <= 0:
        raise ValueError("Invalid dtype/sampling/learning rate")
    if (cfg["num_generations"] < 2 or cfg["generation_batch_size"] % cfg["num_generations"]
            or cfg["generation_batch_size"] != cfg["batch_size"] * cfg["gradient_accumulation_steps"]
            ):
        raise ValueError("Require complete groups and one generation batch per optimizer step")
    return cfg


def torch_dtype(name):
    import torch
    if name == "bf16" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support BF16; choose FP16 consistently for both runs")
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def check_lengths(rows, tokenizer, limit):
    lengths = [len(tokenizer.encode(r["prompt"], add_special_tokens=False)) for r in rows]
    if not lengths or max(lengths) > limit:
        raise ValueError("Empty/overlong prompts; do not silently truncate")
    return {"rows": len(lengths), "max_tokens": max(lengths), "limit": limit}


def merged_identity(path):
    path = Path(path)
    info = read_json(path / "merge_manifest.json")
    if (not info["merge_logits_verified"] or info["base_revision"] != BASE_REVISION
            or info["sft_adapter_sha256"] != SFT_SHA256):
        raise ValueError("Expected verified merge of the selected SFT checkpoint")
    for name, expected in info["files"].items():
        if Path(name).name != name or digest(path / name) != expected:
            raise ValueError("Merged artifact changed: " + name)
    return {"manifest_sha256": digest(path / "merge_manifest.json"), **info}


def base_identity(path):
    path = Path(path)
    expected = {"repo": "Qwen/Qwen3-4B-Base", "revision": BASE_REVISION}
    if read_json(path / "download_manifest.json") != expected:
        raise ValueError("Wrong raw Base model revision")
    return {"kind": "raw_base", **expected,
            "weights_sha256": {p.name: digest(p) for p in sorted(path.glob("*.safetensors"))}}


def resolve_adapter(path):
    path = Path(path).resolve()
    if path.name == "best_adapter":
        run_root = path.parent
        selected = read_json(run_root / "best.json")
        actual = (run_root / selected["adapter_directory"]).resolve()
        if not actual.is_relative_to(path) or digest(actual / "adapter_model.safetensors") != selected["adapter_sha256"]:
            raise ValueError("Best adapter pointer/hash is invalid")
        return actual, run_root
    return path, path.parent


def load_model(path, dtype, adapter=None, require_merge=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    if require_merge:
        merged_identity(path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tokenizer.eos_token_id is None:
        raise ValueError("Missing EOS")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                               torch_dtype=torch_dtype(dtype), attn_implementation="sdpa")
    model.to("cuda:0" if torch.cuda.is_available() else "cpu")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False)
    return model, tokenizer


@contextmanager
def evaluation_mode(model):
    training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(training)
