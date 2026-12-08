# SandboxFusion project judge acceptance

Default execution backend: SandboxFusion at loopback port 18080. Trusted-host comparators and binary/dense mappings remain unchanged. No automatic Docker fallback.

9 source-bound integration tests passed; full suite: 82 tests, 15 explicit integration skips, no failures. Separate SandboxFusion acceptance executes all 9 without skips.

| Dataset | Task | Tests | Correct reference | Deliberately wrong code |
|---|---|---:|---|---|
|MBPP|mbpp_train_603|3|pass|wrong_answer|
|MBPP|mbpp_train_604|15|pass|wrong_answer|
|MBPP|mbpp_train_605|3|pass|wrong_answer|
|CodeContests|cc_f1e2098e576ad3d2|143|pass|wrong_answer|
|CodeContests|cc_ca2131fce49f7b7f|105|pass|wrong_answer|
|CodeContests|cc_7825e28bc480eefc|131|pass|wrong_answer|

All six real-task controls passed. CodeContests includes ratings 800/900/1000 and all public/private/generated tests in the frozen records. Correct references execute through SandboxFusion; expected answers stay outside candidate execution. This checks judge behavior, not model quality.

The adapter sends only code and inputs, uses typed return serialization for MBPP and exact whitespace-token comparison for CodeContests. Runtime, code and configuration hashes bind acceptance evidence. Historical Docker experiments are retained under their original identities and are not relabelled. Cloud direct access requires the documented SSH reverse tunnel; relay/HTTP desktop worker paths use the new default locally.
