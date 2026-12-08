# MBPP374 coverage and middle-only selection

All 374 official training reference checks reused; 342 already-scored SFT profiles reused; only 32 missing profiles generated and scored. Total eight-candidate coverage: 2,992.

| SFT full passes /8 | Tasks |
|---|---:|
|Extreme Hard|102|
|Hard|50|
|Medium|38|
|Easy|47|
|Mastered|137|

135 middle tasks before overlap isolation; six confirmed evaluation overlaps excluded. Frozen GRPO train: 129 tasks (Hard47, Medium37, Easy45). Restored task601=4/8; task927=8/8 excluded. Validation87 unchanged.

The inherited342 profiles keep their original candidates, tests and SandboxFusion rejudge provenance. New object adapters are exercised only by the missing object-input tasks, with official references and wrong-code controls. Full profile and provenance: profile.json. Missing generations: generations/. New judgements: judgements/. This is a model-relative eight-sample profile, not an absolute difficulty ranking.
