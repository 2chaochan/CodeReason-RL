# MBPP374 complete coverage and middle-only GRPO

All 374 official training references already passed SandboxFusion raw-assert
auditing. Reuse that evidence rather than execute the same checks again.
Reuse the 342 original SFT eight-candidate profiles whose complete SandboxFusion
rejudging matched old scores. Generate and judge only the missing 32 profiles.
The resulting 374-task coverage contains 2,992 archived candidates.

Of the 32 missing tasks, 30 had confirmed evaluation-overlap exclusions; two
needed public input-object adapters. The new AST-only Pair/Node adapters expose
constructor/attribute contracts, never reference algorithms or expected answers
to candidates. Input reconstruction occurs only inside the sandbox. Official
references and deliberately wrong functions verify both adapters, and the
source-bound eleven-test SandboxFusion acceptance passes.

Complete difficulty profile: 102 tasks at 0/8, 50 Hard (1–2/8), 38 Medium (3–5/8),
47 Easy (6–7/8), 137 Mastered (8/8). Filter out 0/8 and 8/8 from training. Of the
135 middle tasks, isolate six known evaluation-overlapping tasks: 608, 624, 732,
922, 940, 956. Keep the existing 87-task validation set frozen. Final training
pool: 129 tasks = Hard47 + Medium37 + Easy45. Task601 is restored at 4/8; task927
is 8/8 and excluded. Quarantined743 remains excluded. Raw data are retained.

Profile preparation: `scripts/prepare_mbpp374.py`; generation-only missing-task
module: `grpo.mbpp374_profile`; inherited/new score assembly and curriculum freeze:
`scripts/finish_mbpp374.py`. Data live in `data/processed/MBPP374-Middle`.
The source-bound manifest and profile record hashes are checked by `load_data('v5')`.
Inherited scores retain their historical provenance; they are not relabelled as
newly executed with the fixture extension.

GRPO starts with the original certified merged SFT and a new LoRA adapter,
not the fit64 RL adapter. Keep the fit64 diagnostic recipe for comparison:
binary full-pass reward, LR5e-5, beta0, BF16, rank16, one task with eight fresh
on-policy candidates per update. Uniform129 tasks for eight epochs means
1,032 updates and 8,256 new training candidates. Training consumes prompts/IDs;
it never reuses the SFT profiling answers. Both training and frozen validation
receive greedy evaluations at epoch0..8, with RNG preservation and paired plots.

Complete optimizer/RNG checkpoints are saved every16 steps and also forcibly at
each129-step epoch boundary. This is necessary because129 is not divisible by16.
Queue/HTTP evaluation batches over128 are split without changing order. The
desktop queue worker uses SandboxFusion, not Docker execution fallback. Dataset,
source and runtime identities bind all requests and complete recovery receipts.

Cloud command, with the matching source/data desktop queue worker running:

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
/private/grpo-env-corex/bin/python -m grpo.fit64 \
  --model /private/CodeReason-migration/models/Qwen3-4B-SFT-GRPO \
  --data-version v5 --judge relay \
  --relay-dir /private/outputs/grpo-mbpp374-middle-20261208/queue \
  --output /private/outputs/grpo-mbpp374-middle-20261208/fit
```

This experiment tests the expanded middle-only pool. Fitting alone does not
establish generalization; retain the paired validation curve and individual
predictions. Do not use the official final test for recipe selection.
