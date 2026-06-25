"""
Insurance LLM Evaluation Suite — Streamlit dashboard.

Reads:
  results/promptfoo_results.json   (promptfoo eval output)
  results/ragas_results.csv        (RAGAS per-sample scores)

Run:
  streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
PROMPTFOO_JSON = RESULTS_DIR / "promptfoo_results.json"
RAGAS_CSV = RESULTS_DIR / "ragas_results.csv"

st.set_page_config(page_title="Insurance LLM Eval Suite", page_icon="🛡️", layout="wide")
st.title("🛡️ Insurance LLM Evaluation Suite")
st.caption(
    "Claims classification · Extraction · Compliance — "
    "model comparison with promptfoo + RAGAS. "
    "Human-in-the-loop and audit logging by design."
)


# ---------------------------------------------------------------- promptfoo
def load_promptfoo(path: Path) -> pd.DataFrame | None:
    """Flatten promptfoo results JSON into one row per (test, provider)."""
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data.get("results", {})
    rows = results.get("results", []) if isinstance(results, dict) else results
    records = []
    for r in rows:
        provider = r.get("provider")
        if isinstance(provider, dict):
            provider = provider.get("label") or provider.get("id")
        desc = (r.get("testCase") or {}).get("description") or r.get("description") or ""
        suite = desc.split("-")[0].strip() if "-" in desc else "other"
        suite = {"CL": "Classification", "EX": "Extraction", "CO": "Compliance"}.get(suite, suite)
        records.append(
            {
                "suite": suite,
                "test": desc,
                "provider": provider,
                "passed": bool(r.get("success")),
                "score": r.get("score"),
                "latency_ms": r.get("latencyMs"),
                "cost_usd": r.get("cost"),
            }
        )
    return pd.DataFrame(records) if records else None


df = load_promptfoo(PROMPTFOO_JSON)

st.header("1 · promptfoo — task accuracy by model")
if df is None or df.empty:
    st.info(
        "No promptfoo results found. Run:\n\n"
        "`npx promptfoo@latest eval -c promptfooconfig.yaml`"
    )
else:
    pass_rate = (
        df.groupby("provider")["passed"].mean().mul(100).round(1).rename("pass rate %")
    )
    c1, c2, c3 = st.columns(3)
    for col, (prov, rate) in zip([c1, c2, c3], pass_rate.items()):
        col.metric(prov, f"{rate} %")

    st.subheader("Pass rate by suite × model")
    pivot = (
        df.pivot_table(index="suite", columns="provider", values="passed", aggfunc="mean")
        .mul(100)
        .round(1)
    )
    st.bar_chart(pivot)
    st.dataframe(pivot, width='stretch')

    st.subheader("Latency & cost")
    perf = (
        df.groupby("provider")
        .agg(median_latency_ms=("latency_ms", "median"), total_cost_usd=("cost_usd", "sum"))
        .round(4)
    )
    st.dataframe(perf, width='stretch')

    st.subheader("Failures (drill-down)")
    failures = df[~df["passed"]].sort_values(["suite", "test"])
    if failures.empty:
        st.success("No failures. 🎉")
    else:
        sel = st.multiselect(
            "Filter by provider", sorted(df["provider"].dropna().unique().tolist())
        )
        view = failures[failures["provider"].isin(sel)] if sel else failures
        st.dataframe(
            view[["suite", "test", "provider", "score"]], width='stretch'
        )

# ------------------------------------------------------------------- RAGAS
st.header("2 · RAGAS — RAG quality (faithfulness first)")
if not RAGAS_CSV.exists():
    st.info("No RAGAS results found. Run:\n\n`python ragas_eval/run_ragas.py`")
else:
    rdf = pd.read_csv(RAGAS_CSV)
    metric_cols = [c for c in rdf.columns if rdf[c].dtype.kind == "f"]
    if metric_cols:
        cols = st.columns(len(metric_cols))
        for col, m in zip(cols, metric_cols):
            col.metric(m, f"{rdf[m].mean():.3f}")
        st.bar_chart(rdf[metric_cols])

    faith = next((c for c in metric_cols if "faithfulness" in c.lower()), None)
    if faith is not None:
        worst = rdf.sort_values(faith).head(5)
        st.subheader("Lowest-faithfulness samples (hallucination risk)")
        show_cols = [c for c in ["user_input", "response", faith] if c in worst.columns]
        st.dataframe(worst[show_cols], width='stretch')

st.divider()
st.caption(
    "Compliance note: these evals are decision support. Final underwriting, "
    "pricing and claims decisions remain with accountable humans "
    "(GDPR Art. 22, EU AI Act high-risk obligations)."
)
