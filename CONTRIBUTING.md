# Contributing

1. Fork, branch from `main` (`feat/<topic>` or `test/<topic>`).
2. New test cases: follow ID prefixes `CL-`, `EX-`, `CO-` and include a one-line
   `description` explaining the failure mode being tested.
3. No real customer data — synthetic PII only.
4. CI runs the full promptfoo + RAGAS pipeline on PRs touching `prompts/`,
   `tests/` or `promptfooconfig.yaml`. The faithfulness gate (>= 0.90) must pass.
5. Keep prompts and assertions deterministic where possible (temperature 0).
