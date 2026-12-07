# Stage 2: 64 training tasks, eight epochs

Start from the certified merged SFT, with a fresh LoRA adapter. Keep the successful
16-task diagnostic recipe: binary full-test reward, LR 5e-5, beta 0, BF16, LoRA
rank 16, temperature 0.8, top_p 0.95, eight fresh candidates per task. This is a
scale-up of that fit diagnostic, not a claim that the earlier dense-reward recipe
has been repaired.

Select 64 independent v4 training tasks from the stationary SFT eight-candidate
profile, all with 1–7 fully correct candidates. The deterministic order prefers
3–5 successes and includes the prior 16 tasks. No validation outcomes enter
selection. Profile model identity, prompts, tests and reference code are checked.
Each epoch visits all 64 tasks once, with new on-policy sampling: 512 optimizer
updates and 4,096 training candidates across eight epochs.

At epoch 0 and after every epoch, evaluate one greedy completion on each of the
same fixed 64 training tasks and the frozen 87 validation tasks. Save individual
predictions, full-test judgements and aggregate pass rates. Restore training RNG
after evaluation. Both panels of `training-generalization-curves.png` use the
same greedy full-test pass metric and include the SFT baseline. Online sampled
training success is recorded separately; it is not substituted for held-out
evaluation. These 87 tasks have been evaluated in previous recipe development;
they are validation data, not a pristine final test. The official 500-task test
split is not used here.

Complete optimizer/scheduler/RNG checkpoints are sealed every 16 updates, before
epoch evaluation. Recovery requires an identical run identity, verified complete
checkpoint and rollback of uncommitted journals. Partial paired evaluations may
reuse completed results only for that same policy. Infrastructure errors never
become rewards. After completion, verify eight distinct-task coverage rounds,
changed adapter and unchanged SFT reference, then archive logs, paired curves and
the final adapter. Interpret fitting and validation gains separately: improved
training fit alone does not demonstrate generalization.

Cloud command (with the matching local Docker queue worker running):

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
/private/grpo-env-corex/bin/python -m grpo.fit64 \
  --model /private/CodeReason-migration/models/Qwen3-4B-SFT-GRPO \
  --output /private/outputs/grpo-fit64-20261208/fit \
  --data-version v4 --judge relay \
  --relay-dir /private/outputs/grpo-fit64-20261208/queue
```
