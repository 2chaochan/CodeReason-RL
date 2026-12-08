# CodeContests-Profile100

This phase profiles the certified current SFT; it does not perform gradient updates.
The candidate source is the local CodeContests training split only, Codeforces
rating 800–1200 with Python3 references, excluding interactive/file I/O tasks.
Initial counts: 13,328 train; 1,462 in rating range; 1,444 Python3; 1,440 standard I/O.
Conservative output-checker screening and normalized-description duplicate removal
against reserved CodeContests validation/test leaves 1,151 candidates. Heuristics
are not a proof of unique output. Uncertain/special-checker tasks must be reviewed
before broad RL use.

Freeze a deterministic hash ordering (seed 20261208) and select reference-verified
tasks with quotas 800:40, 900:25, 1000:20, 1100:10, 1200:5. No model outcomes or
heldout scores enter selection. All deduplicated public/private/generated tests
are used. A task needs a Python3 reference passing all tests. When a Python3
incorrect solution is available, at least one such control must be rejected.
Unsupported or failed references are recorded, not relabelled as model failure.

The new stdio Docker controller starts a fresh Python child per test, with a
three-second wall limit, bounded outputs and the existing pinned image,
read-only filesystem, no mounts/network and container memory/process limits.
Only code and inputs enter Docker; expected outputs remain on the trusted host.
The first comparator uses exact whitespace-separated tokens. Float-tolerance
and constructive/multi-answer tasks require explicit future checker support.
This differs from the existing MBPP callable-function interface, which remains
available unchanged. Infrastructure errors abort work without assigning reward.

For each frozen task, generate one greedy completion and eight fresh sampled
completions from the merged SFT, BF16, temperature .8, top_p .95, top_k 0, fixed
per-task seeds, maximum completion 1,024 tokens. Prompts exceeding 4,096 tokens
are explicitly excluded and reported, never silently truncated. Only task IDs,
ratings, names and prompts go to the GPU; reference solutions and private tests
remain local. The archived generations support reproducible offline rejudging.

Report greedy full-test pass, observed any-success-in-eight, 0/8 and 8/8 counts,
mixed binary-reward groups (1–7/8), length truncation, token lengths, judging cost,
syntax/runtime/timeout/wrong-answer statuses and rating breakdowns. Runtime or
wrong-answer status alone cannot establish an input/output-format root cause.

Predeclared decision guide, not a claimed outcome: if over 80% are 0/8, inspect
format/length failures and prioritize competition-format SFT if capability is
insufficient. If 50–80% are 0/8, consider lower difficulty and learnable-task
selection. Over 40% mixed-success groups supports a small GRPO pilot, subject to
judge reliability and cost checks. No mixed GRPO or adaptation SFT is launched
automatically by this profiling phase. HumanEval and official MBPP final tests
are excluded. Potential cross-dataset semantic contamination still requires
review before the eventual mixed-training dataset is frozen.

Artifacts: `data/processed/CodeContests-Profile100`, and
`reports/experiments/codecontests-profile100`. Background execution is controlled
through the existing private SSH/Jupyter tunnel and local Docker. Local power,
Docker and the tunnel must remain available.
