"""Export a Markdown summary (results/SUMMARY.md) from promptfoo + RAGAS outputs.

Usage: python scripts/export_results.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RESULTS = Path("results")


def promptfoo_table() -> str:
    path = RESULTS / "promptfoo_results.json"
    if not path.exists():
        return "_promptfoo results not found — run `scripts/run_eval.sh` first._"
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data.get("results", {})
    rows = results.get("results", []) if isinstance(results, dict) else results
    records = []
    for r in rows:
        provider = r.get("provider")
        if isinstance(provider, dict):
            provider = provider.get("label") or provider.get("id")
        desc = (r.get("testCase") or {}).get("description") or ""
        prefix = desc.split("-")[0].strip()
        suite = {"CL": "Classification", "EX": "Extraction", "CO": "Compliance"}.get(prefix, "Other")
        records.append({"suite": suite, "provider": provider, "passed": bool(r.get("success"))})
    if not records:
        return "_No test rows in promptfoo output._"
    df = pd.DataFrame(records)
    pivot = (
        df.pivot_table(index="suite", columns="provider", values="passed", aggfunc="mean")
        .mul(100).round(1)
    )
    overall = df.groupby("provider")["passed"].mean().mul(100).round(1).to_frame("ALL").T
    return pd.concat([pivot, overall]).to_markdown()


def ragas_table() -> str:
    path = RESULTS / "ragas_results.csv"
    if not path.exists():
        return "_RAGAS results not found._"
    df = pd.read_csv(path)
    metric_cols = [c for c in df.columns if df[c].dtype.kind == "f"]
    return df[metric_cols].mean().round(4).to_frame("mean score").to_markdown()


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    md = (
        f"# Insurance LLM Evaluation Suite — Results\n\n"
        f"Generated: {datetime.now(timezone.utc).isoformat()}\n\n"
        f"## promptfoo pass rates (%)\n\n{promptfoo_table()}\n\n"
        f"## RAGAS mean scores\n\n{ragas_table()}\n"
    )
    out = RESULTS / "SUMMARY.md"
    out.write_text(md, encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
