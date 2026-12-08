# MBPP official-reference SandboxFusion audit

Scope: all 974 tasks in the local official full snapshot (374 train, 90 validation, 500 test, 10 prompt). References only; no model generation, training, dataset edits or model benchmark score. This explicitly authorized reference audit includes official test references but does not select model checkpoints.

## Findings

- Direct official reference execution: 973/974 passed all primary tests at the initial 3-second per-call budget. Task test/123 exceeded that budget under four-way concurrency.
- A separate 30-second-budget recheck of task 123 passed all three tests; the slowest took about 2.69 seconds without the batch load. Thus all 974 official references have passed their primary tests with this explicitly recorded timing exception.
- All 16 supplied challenge assertions passed. Primary tests: 2,922; challenge tests: 16.
- Production function-call adapter at its existing 2-second test limit: 968 pass, 1 timeout, 5 unsupported. No raw-pass / supported-production-wrong-answer discrepancy was found. Unsupported is not a failed model answer.

| Official split | Tasks | Direct primary pass at initial limit | Production pass | Timeout | Unsupported |
|---|---:|---:|---:|---:|---:|
|train|374|374|372|0|2|
|validation|90|90|90|0|0|
|test|500|499|496|1|3|
|prompt|10|10|10|0|0|

## Adapter gaps

| Split | Official task ID | Reason |
|---|---:|---|
|test|342|custom_class_requires_fixture_adapter|
|test|367|custom_class_requires_fixture_adapter|
|test|486|unsupported test expression: BinOp|
|train|601|custom_class_requires_fixture_adapter|
|train|927|custom_class_requires_fixture_adapter|

These five references execute successfully with their official assertion tests through SandboxFusion. Their limitations belong to the trusted function-call test adapter: four need class/fixture contracts, and one needs an additional expression adapter. This audit does not relax production time limits or silently introduce class fixtures.

## Method and evidence

Only the official `code`, `test_setup_code`, `test_list` and `challenge_test_list` fields were used. Official code is defined before its fixture setup, then each assertion executes in a fresh SandboxFusion request. A completion marker confirms the assertion completed; Python assertions are explicitly enabled. The production path separately calls the existing trusted-host comparator via the typed worker. Executable code and assertions never run on the host.

Source parquet hashes, runtime fingerprints and validator hash are in run.json; individual responses and adapter results are in tasks/ locally (per-task raw responses are not included in Git). summary.json records original-limit outcomes without rewriting them; timeout-recheck.json records the separate relaxed check. per-task.csv is the consolidated table.

A preliminary interrupted run in the sibling directory without -v2 used incorrect fixture initialization order and is explicitly invalidated there. Only this v2 directory is the final evidence.

Reproduce:
```powershell
python scripts/verify_mbpp_official_sandboxfusion.py --output outputs/mbpp-official-reference-audit
```

Reference positives validate execution and expected positive judgements; they do not alone prove rejection of every incorrect program. The separate SandboxFusion integration acceptance tests cover negative answers, printed-PASS spoofing, resource limits and infrastructure failures.
