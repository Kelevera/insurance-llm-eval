"""
RAGAS evaluation for the Insurance LLM Evaluation Suite.

Evaluates a RAG pipeline's answers on insurance policy / regulatory
questions using four core RAGAS metrics, with Claude as the judge LLM.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    export OPENAI_API_KEY=sk-...          # only needed for embeddings
    python ragas_eval/run_ragas.py \
        --data ragas_eval/data/insurance_rag_dataset.jsonl \
        --out results/ragas_results.csv

Design notes:
- Judge LLM = Claude (deterministic, temperature 0) for reproducible grading.
- Metrics: faithfulness (hallucination guard), answer relevancy,
  context precision, context recall. In insurance, faithfulness is the
  metric that matters most: an answer that invents a policy clause is a
  compliance incident, not a UX bug.
- Every run writes a timestamped audit log (JSON) — non-negotiable for
  regulated environments.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from langchain_anthropic import ChatAnthropic
from langchain_openai import OpenAIEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ragas_eval")

JUDGE_MODEL = os.environ.get("RAGAS_JUDGE_MODEL", "claude-sonnet-4-6")
EMBEDDING_MODEL = os.environ.get("RAGAS_EMBEDDING_MODEL", "text-embedding-3-small")


def load_dataset(path: Path) -> EvaluationDataset:
    """Load a JSONL file with RAGAS-schema rows into an EvaluationDataset."""
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            missing = {"user_input", "retrieved_contexts", "response", "reference"} - row.keys()
            if missing:
                raise ValueError(f"Line {i}: missing fields {missing}")
            rows.append(row)
    if len(rows) == 0:
        raise ValueError(f"No samples found in {path}")
    log.info("Loaded %d evaluation samples from %s", len(rows), path)
    return EvaluationDataset.from_list(rows)


def build_judge() -> LangchainLLMWrapper:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Aborting.")
    llm = ChatAnthropic(model=JUDGE_MODEL, temperature=0, max_tokens=2048)
    return LangchainLLMWrapper(llm)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path("ragas_eval/data/insurance_rag_dataset.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/ragas_results.csv"))
    args = parser.parse_args()

    dataset = load_dataset(args.data)
    judge = build_judge()
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=EMBEDDING_MODEL))

    metrics = [
        Faithfulness(llm=judge),
        AnswerRelevancy(llm=judge, embeddings=embeddings),
        ContextPrecision(llm=judge),
        ContextRecall(llm=judge),
    ]

    log.info("Running RAGAS with judge=%s ...", JUDGE_MODEL)
    result = evaluate(dataset=dataset, metrics=metrics)

    df = result.to_pandas()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    log.info("Per-sample scores written to %s", args.out)

    # ---- Audit log (regulated-industry requirement) --------------------
    summary = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "judge_model": JUDGE_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "dataset": str(args.data),
        "n_samples": len(df),
        "mean_scores": {
            col: round(float(df[col].mean()), 4)
            for col in df.columns
            if df[col].dtype.kind == "f"
        },
    }
    audit_path = args.out.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Audit log written to %s", audit_path)

    print("\n=== RAGAS summary ===")
    for k, v in summary["mean_scores"].items():
        print(f"{k:>25}: {v:.4f}")

    # Faithfulness gate: fail CI if hallucination guard drops below 0.90
    faith_cols = [c for c in summary["mean_scores"] if "faithfulness" in c.lower()]
    if faith_cols and summary["mean_scores"][faith_cols[0]] < 0.90:
        log.error("Faithfulness below 0.90 threshold — failing run.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
