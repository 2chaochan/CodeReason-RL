"""Eight sampled SFT answers per independent MBPP training task, no training."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import time

from grpo.common import (ROOT, check_lengths, digest, environment, evaluation_mode,
                         fingerprint, load_config, load_data, load_model,
                         merged_identity, read_json, source_hashes, write_json)
from grpo.sample_diagnostic import task_paths, task_seed, make_judgement, check_judgement
from codereason.rewards.execution import rewards, group_metrics

PROTOCOL = "sft-training-pool-eight-samples-v1"
CATEGORIES = ("Extreme Hard", "Hard", "Medium", "Easy", "Mastered")


def difficulty(passed):
    if type(passed) is not int or not 0 <= passed <= 8:
        raise ValueError("Expected 0..8 fully passing candidates")
    return CATEGORIES[0 if passed == 0 else 1 if passed <= 2 else 2 if passed <= 5 else 3 if passed <= 7 else 4]


def load_pool():
    a, ai = load_data("v1")
    b, bi = load_data("v2")
    selection_path = ROOT/"data/processed/MBPP-GRPO-v2/selection.jsonl"
    manifest = read_json(ROOT/"data/manifests/mbpp_grpo.v2.json")
    if digest(selection_path) != next(x["sha256"] for x in manifest["artifacts"] if x["path"] == selection_path.relative_to(ROOT).as_posix()):
        raise ValueError("Selection/quarantine provenance changed")
    import json
    selection_rows = list(map(json.loads, selection_path.read_text(encoding="utf-8").splitlines()))
    if fingerprint(selection_rows) != manifest["binding"]["selection_sha256"]:
        raise ValueError("Selection semantic fingerprint changed")
    selection = {r["task_id"]:r for r in selection_rows}
    v2 = {r["task_id"]:r for r in b["train"]}
    if not set(v2).issubset({r["task_id"] for r in a["train"]}):
        raise ValueError("Unexpected v2 pool membership")
    rows = []
    for row in a["train"]:
        updated = v2.get(row["task_id"], row)
        if updated["prompt"] != row["prompt"] or updated["split"] != "train":
            raise ValueError("Training prompt/split differs")
        rows.append(updated)
    info = {"v1":ai, "v2":bi, "selection_sha256":digest(selection_path),
            "pool_fingerprint":fingerprint(rows), "independent_tasks":len(rows),
            "v2_tasks":sorted(v2), "policy":"all unique verified v1 train tasks; use frozen v2 tests where available",
            "quarantined":{t:r["reason"] for t,r in selection.items() if r["stratum"].startswith("quarantined")}}
    return rows, info


def check_generation(g, row, binding, seed):
    if (g["binding"] != binding or g["task_id"] != row["task_id"]
            or g["record_sha256"] != fingerprint(row) or g["task_seed"] != task_seed(seed,row["task_id"])):
        raise ValueError("Stale or misaligned training candidate cache")
    cs = g["candidates"]
    if (len(cs) != 8 or [c["sample_index"] for c in cs] != list(range(8))
            or any(c["kind"] != "sampled" or not isinstance(c["completion"],str)
                   or type(c["generated_tokens"]) is not int or type(c["truncated"]) is not bool for c in cs)
            or fingerprint(cs) != g["candidates_sha256"]):
        raise ValueError("Incomplete/corrupt eight-candidate cache")
    return g


def evaluate_task(row, output, binding, seed, generate, backend=None):
    gp,jp = task_paths(output,row["task_id"])
    if gp.exists():
        g = check_generation(read_json(gp),row,binding,seed)
    else:
        cs = generate(row,task_seed(seed,row["task_id"]))
        g = {"binding":binding,"task_id":row["task_id"],"record_sha256":fingerprint(row),
             "task_seed":task_seed(seed,row["task_id"]),"candidates":cs,"candidates_sha256":fingerprint(cs)}
        check_generation(g,row,binding,seed)
        write_json(gp,g)
    if jp.exists():
        check_judgement(read_json(jp),g,row)
    elif backend is not None:
        write_json(jp,make_judgement(g,row,backend.batch([(c["completion"],row) for c in g["candidates"]])))
    return g


def task_result(row,g,j,info):
    rs = [rewards(r) for r in j["results"]]
    passed = sum(r["all_pass"] for r in rs)
    quarantine = info["quarantined"].get(row["task_id"])
    dense = group_metrics([r["dense"] for r in rs])
    return {"task_id":row["task_id"],"samples":8,"fully_passed":passed,"difficulty":difficulty(passed),
            "full_pass_fraction":passed/8,"dense_rewards":[r["dense"] for r in rs],
            "dense_group":dense,"binary_has_relative_signal":0 < passed < 8,
            "priority_grpo":not quarantine and 1 <= passed <= 5,
            "in_v2":row["task_id"] in info["v2_tasks"],"total_tests":len(row["tests"]),
            "unique_candidates":len({c["completion"] for c in g["candidates"]}),
            "truncated_candidates":sum(c["truncated"] for c in g["candidates"]),
            "quarantined":bool(quarantine),"quarantine_reason":quarantine}


def summarize(output):
    out = Path(output); run = read_json(out/"run.json"); identity = run["identity"]
    rows,info = load_pool(); lookup = {r["task_id"]:r for r in rows}
    if fingerprint(identity) != run["fingerprint"] or identity["pool"] != info:
        raise ValueError("Frozen profile identity or data differs")
    ids = identity["task_ids"]
    if len(set(ids)) != len(ids) or not set(ids).issubset(lookup):
        raise ValueError("Expected unique training identifiers only")
    generated=0; tasks=[]; statuses=Counter()
    for t in ids:
        gp,jp=task_paths(out,t)
        if not gp.exists():continue
        g=check_generation(read_json(gp),lookup[t],run["fingerprint"],identity["sampling"]["seed"]); generated+=1
        if not jp.exists():continue
        j=check_judgement(read_json(jp),g,lookup[t]);tasks.append(task_result(lookup[t],g,j,info))
        statuses.update(r["status"] for r in j["results"])
    result=aggregate(tasks,len(ids),generated)
    result.update(protocol=PROTOCOL,debug_subset=identity["debug_subset"],candidate_statuses=dict(statuses))
    write_json(out/"metrics.json",result)
    return result


def aggregate(tasks,expected,generated):
    eligible=[t for t in tasks if not t["quarantined"]]
    return {"complete":len(tasks)==expected,"expected_tasks":expected,"generated_tasks":generated,"judged_tasks":len(tasks),
            "sampled_candidates":len(tasks)*8,"fully_passed_candidates":sum(t["fully_passed"] for t in tasks),
            "difficulty_counts_all":{c:sum(t["difficulty"]==c for t in tasks) for c in CATEGORIES},
            "eligible_tasks":len(eligible),"difficulty_counts_eligible":{c:sum(t["difficulty"]==c for t in eligible) for c in CATEGORIES},
            "quarantined_tasks":[t["task_id"] for t in tasks if t["quarantined"]],
            "priority_grpo_tasks":[t["task_id"] for t in eligible if t["priority_grpo"]],
            "extreme_hard_with_dense_signal":[t["task_id"] for t in eligible if t["fully_passed"]==0 and not t["dense_group"]["zero_variance"]],
            "tasks":tasks,"scope":"Model-relative eight-draw training diagnostic. Zero/eight is budget-limited; no evaluation-set use or automatic training mutation."}


def merge_shards(folders,output):
    all_tasks=[]; runs=[]; shared=None; statuses=Counter()
    for folder in folders:
        run=read_json(Path(folder)/"run.json");identity=run["identity"]
        common={k:v for k,v in identity.items() if k not in {"task_ids","shard"}}
        if identity["debug_subset"] or (shared is not None and common!=shared):
            raise ValueError("Cannot merge debug subsets or unmatched SFT profiles")
        shared=common; m=summarize(folder)
        if not m["complete"]:raise ValueError("Shard is incomplete")
        all_tasks.extend(m["tasks"]);statuses.update(m["candidate_statuses"]);runs.append(run["fingerprint"])
    rows,info=load_pool();by_id={t["task_id"]:t for t in all_tasks}
    if len(by_id)!=len(all_tasks) or set(by_id)!={r["task_id"] for r in rows}:
        raise ValueError("Overlapping or missing training tasks")
    tasks=[by_id[r["task_id"]] for r in rows]
    result=aggregate(tasks,len(rows),len(rows));result.update(protocol=PROTOCOL,identity=shared,shard_fingerprints=runs,candidate_statuses=dict(statuses))
    out=Path(output);write_json(out/"metrics.json",result)
    fields=("task_id","fully_passed","samples","difficulty","priority_grpo","in_v2","total_tests","unique_candidates","truncated_candidates","quarantined","quarantine_reason")
    with (out/"difficulty.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(tasks)
    for label,ids in {"priority_grpo":result["priority_grpo_tasks"],
                      "extreme_hard":[t["task_id"] for t in tasks if not t["quarantined"] and t["fully_passed"]==0]}.items():
        write_json(out/(label+".json"),{"task_ids":ids,"source_pool":info,"provenance":"Task IDs only; no new curriculum applied"})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--num-shards",type=int,default=1);p.add_argument("--shard-index",type=int,default=0)
    p.add_argument("--limit",type=int);p.add_argument("--resume",action="store_true");p.add_argument("--deferred-judge",type=Path)
    args=p.parse_args()
    if args.seed<0 or not 0<=args.shard_index<args.num_shards or (args.limit is not None and args.limit<1):p.error("Invalid seed/shard/limit")
    env=environment();cfg=load_config(ROOT/"grpo/configs/default.json");rows,info=load_pool()
    rows=rows[args.shard_index::args.num_shards]
    if args.limit:rows=rows[:args.limit]
    if not rows:p.error("Empty shard")
    if args.deferred_judge:
        judge=read_json(args.deferred_judge);backend=None
        if judge["kind"]!="training-pool-relay-local-docker" or judge["pool"]!=info or judge["code"]!=source_hashes():raise ValueError("Relay identity differs")
    else:
        from grpo.backend import LocalJudge
        backend=LocalJudge();judge=backend.identity
    identity={"protocol":PROTOCOL,"model":merged_identity(args.model),"pool":info,"task_ids":[r["task_id"] for r in rows],
              "debug_subset":args.limit is not None,"shard":{"count":args.num_shards,"index":args.shard_index},
              "sampling":{"samples":8,"seed":args.seed,"temperature":cfg["temperature"],"top_p":cfg["top_p"],"top_k":0,
                          "max_new_tokens":cfg["max_completion_length"],"dtype":cfg["dtype"],"batching":"one batch of eight, no greedy",
                          "task_seed_rule":"sha256(seed,task_id) first32bits modulo 2**31"},
              "judge":judge,"code":source_hashes(),"packages":env["packages"],"gpu":env["gpu"]}
    binding=fingerprint(identity);out=args.output.resolve()
    if out.exists() and any(out.iterdir()):
        if not args.resume or read_json(out/"run.json")["fingerprint"]!=binding:raise ValueError("Existing profile requires identical --resume")
    else:
        if args.resume:raise ValueError("No profile to resume")
        write_json(out/"run.json",{"identity":identity,"fingerprint":binding,"environment":env})
    (out/"judgements").mkdir(exist_ok=True)
    pending=[]
    for row in rows:
        gp,_=task_paths(out,row["task_id"])
        if gp.exists():check_generation(read_json(gp),row,binding,args.seed)
        else:pending.append(row)
    if pending:
        import torch
        from transformers import GenerationConfig,set_seed
        model,tokenizer=load_model(args.model,cfg["dtype"],require_merge=False)
        write_json(out/"lengths.json",check_lengths(rows,tokenizer,cfg["max_prompt_tokens"]))
        def generate(row,seed):
            set_seed(seed);inputs=tokenizer(row["prompt"],add_special_tokens=False,return_tensors="pt").to(model.device)
            config=GenerationConfig(do_sample=True,num_return_sequences=8,temperature=cfg["temperature"],top_p=cfg["top_p"],top_k=0,
                                    max_new_tokens=cfg["max_completion_length"],use_cache=True,repetition_penalty=1.0,
                                    eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id)
            with evaluation_mode(model),torch.inference_mode():ids=model.generate(**inputs,generation_config=config)[:,inputs.input_ids.shape[1]:].tolist()
            cs=[]
            for i,tokens in enumerate(ids):
                if tokenizer.eos_token_id in tokens:tokens=tokens[:tokens.index(tokenizer.eos_token_id)+1]
                cs.append({"kind":"sampled","sample_index":i,"completion":tokenizer.decode(tokens,skip_special_tokens=True),
                           "generated_tokens":len(tokens),"truncated":not tokens or tokens[-1]!=tokenizer.eos_token_id})
            return cs
    else:
        def generate(row,seed):raise AssertionError("Unexpected resampling")
    start=time.monotonic()
    for i,row in enumerate(rows,1):
        evaluate_task(row,out,binding,args.seed,generate,backend)
        print({"generated":i,"tasks":len(rows),"seconds":round(time.monotonic()-start,1)},flush=True)
    write_json(out/"generation-finished.json",{"finished":True,"tasks":len(rows)})
    summarize(out)


if __name__=="__main__":main()
