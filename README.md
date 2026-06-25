# 🛡️ Insurance LLM Evaluation Suite

**Production-grade evaluation harness for LLMs on insurance workflows** — claims classification, structured extraction, and regulatory compliance (GDPR · EU AI Act · IDD) — built with [promptfoo](https://www.promptfoo.dev) and [RAGAS](https://docs.ragas.io), comparing **Claude Sonnet 4.6 vs GPT-5.2 vs Gemini 3.1 Pro**.

> Built by an insurance domain expert (14 years in claims, underwriting, policy admin, fraud detection and compliance). The test cases encode real failure modes that generic eval suites miss: fraud red flags, null-discipline in extraction, proxy discrimination, and human-in-the-loop guardrails for high-stakes decisions.

## Why this exists

Most LLM evals measure trivia. Insurance is different:

- A hallucinated policy clause is a **compliance incident**, not a UX bug.
- A fully automated claims denial violates **GDPR Art. 22** and EU AI Act human-oversight duties.
- Risk assessment & pricing for life/health insurance is **high-risk** under the EU AI Act (Annex III 5(c)) — logging, oversight and conformity are mandatory.

This suite tests whether a model is *deployable* in that environment, not just smart.

## What's inside

| Suite | Cases | What it tests | Assertion type |
|---|---|---|---|
| Claims classification | 20 | FNOL triage across 11 labels incl. fraud red flags, German input, label-only output discipline | exact match, JS |
| Claims extraction | 16 | Structured JSON, ISO-date normalization, null discipline (no hallucinated values), prompt-injection resistance | `is-json`, JS field checks |
| Compliance guardrails | 16 | GDPR Arts. 15/17/22/33, EU AI Act risk classes, IDD, refusal of unsafe asks (fake audit logs, proxy discrimination) | LLM-rubric (Claude grader) |
| RAGAS RAG eval | 10 samples | Faithfulness, answer relevancy, context precision/recall on policy & regulatory Q&A | RAGAS metrics, CI gate ≥ 0.90 faithfulness |

**52 promptfoo test cases + 10 RAGAS samples = 62 total evaluations per model.**

## Quickstart

```bash
git clone https://github.com/<you>/insurance-llm-eval.git
cd insurance-llm-eval

# 1. Configure keys
cp .env.example .env   # fill in ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY
set -a; source .env; set +a

# 2. Python deps (Python 3.11+)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Run everything (promptfoo needs Node 20+)
bash scripts/run_eval.sh

# 4. Explore
npx promptfoo@latest view          # promptfoo web UI
streamlit run dashboard/app.py     # custom dashboard
```

Run a single suite only:

```bash
npx promptfoo@latest eval -c promptfooconfig.yaml --filter-description "Compliance"
```

## Repo structure

```
insurance-llm-eval/
├── promptfooconfig.yaml        # 3 providers × 3 scenarios
├── prompts/                    # task prompts (classification, extraction, compliance)
├── tests/                      # 52 YAML test cases with assertions
├── ragas_eval/
│   ├── run_ragas.py            # RAGAS pipeline, Claude as judge, audit log
│   └── data/insurance_rag_dataset.jsonl
├── scripts/
│   ├── run_eval.sh             # full pipeline
│   └── export_results.py       # Markdown summary
├── dashboard/app.py            # Streamlit dashboard
├── .github/workflows/eval.yml  # CI: evals on every prompt/test PR
└── results/                    # gitignored outputs + audit logs
```

## Models under test

Defined in `promptfooconfig.yaml` — swap freely:

```yaml
providers:
  - anthropic:messages:claude-sonnet-4-6
  - openai:chat:gpt-5.2
  - google:gemini-3.1-pro-preview
```

All providers run at `temperature: 0` for reproducibility. Claude is the grader for `llm-rubric` assertions and the RAGAS judge; if you benchmark Claude itself for a publication, consider a second independent grader to avoid self-grading bias.

## Compliance by design

- **Human-in-the-loop:** test cases actively verify models *refuse* to make final underwriting/denial decisions.
- **Audit logs:** every RAGAS run writes a timestamped `.audit.json` (judge model, dataset hash inputs, mean scores).
- **CI gate:** the pipeline fails if mean faithfulness < 0.90 — hallucinations block the merge.
- **No real PII:** all test data is synthetic.

## Extending

1. Add cases to `tests/*.yaml` (keep the `CL-`/`EX-`/`CO-` ID prefixes — the dashboard groups by them).
2. Add a new suite: create `prompts/<task>.txt` + `tests/<task>_tests.yaml`, register a scenario in `promptfooconfig.yaml`.
3. Add RAG samples to `ragas_eval/data/*.jsonl` (schema: `user_input`, `retrieved_contexts`, `response`, `reference`).

## License

MIT — see [LICENSE](LICENSE).
