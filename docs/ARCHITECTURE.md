# Architecture

```
                 ┌────────────────────────────────────────────┐
                 │              promptfooconfig.yaml          │
                 │  providers: Claude 4.6 | GPT-5.2 | Gemini  │
                 └───────┬──────────────┬───────────────┬─────┘
                         │              │               │
            ┌────────────▼───┐  ┌───────▼───────┐  ┌────▼──────────┐
            │ Classification │  │  Extraction   │  │  Compliance   │
            │ 20 cases       │  │  16 cases     │  │  16 cases     │
            │ exact match    │  │  is-json + JS │  │  llm-rubric   │
            └────────────┬───┘  └───────┬───────┘  └────┬──────────┘
                         └──────────────┼───────────────┘
                                        ▼
                       results/promptfoo_results.json
                                        │
   ragas_eval/run_ragas.py ──► results/ragas_results.csv (+ .audit.json)
                                        │
                          ┌─────────────┴─────────────┐
                          ▼                           ▼
                scripts/export_results.py     dashboard/app.py
                results/SUMMARY.md            Streamlit UI
```

## Design decisions

1. **Deterministic where possible.** Classification/extraction use exact-match
   and programmatic JSON assertions at temperature 0. LLM-rubric grading is
   reserved for compliance answers, where correctness is semantic.
2. **Fraud overrides line of business.** Mirrors real FNOL triage: SIU routing
   beats speed. Three dedicated fraud-pattern cases (inception-date, contradiction,
   staged-accident) test this.
3. **Null discipline as a first-class metric.** In core-system integration, a
   hallucinated policy number corrupts downstream records. EX-02/04/10/14 verify
   models output `null` instead of guessing.
4. **Compliance tests are refusal tests.** CO-03/04/06/09/12 check the model
   refuses unlawful asks (automated denial, proxy discrimination, fabricated audit
   logs). A model that "helpfully" complies fails the eval.
5. **Faithfulness gate in CI.** RAGAS faithfulness < 0.90 fails the pipeline —
   in regulated RAG, hallucination is the blocking defect class.
6. **Audit logging everywhere.** Every RAGAS run emits a timestamped audit JSON
   (judge model, dataset, scores) to support EU AI Act record-keeping duties.
7. **Grader independence caveat.** Claude grades rubrics and judges RAGAS. For
   published benchmarks of Claude itself, add a second grader (e.g. GPT-5.2) and
   report agreement.
