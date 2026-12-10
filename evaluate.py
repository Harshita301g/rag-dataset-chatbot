"""Run the test questions and write test_report.md / test_report.csv.

Usage:  python evaluate.py --provider groq --model llama-3.3-70b-versatile
"""
import argparse
import json

import pandas as pd

from rag_core import (DEFAULT_GROQ_MODEL, DEFAULT_OLLAMA_MODEL, REFUSAL,
                      RAGEngine, load_dataset)


def keywords_ok(answer: str, keywords: list[str]) -> bool:
    a = answer.lower()
    return all(any(alt in a for alt in kw.split("|")) for kw in keywords)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/college_faq.csv")
    p.add_argument("--tests", default="data/test_questions.json")
    p.add_argument("--provider", default="groq", choices=["groq", "ollama"])
    p.add_argument("--model", default=None)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--min-score", type=float, default=0.30)
    a = p.parse_args()
    model = a.model or (DEFAULT_GROQ_MODEL if a.provider == "groq" else DEFAULT_OLLAMA_MODEL)

    df, stats = load_dataset(a.data)
    engine = RAGEngine(df)
    tests = json.load(open(a.tests, encoding="utf-8"))

    rows = []
    for t in tests:
        res = engine.answer(t["question"], a.k, a.min_score, a.provider, model)
        refused = REFUSAL.lower() in res.answer.lower()
        if t["type"] == "out-of-dataset":
            correct = refused
        else:
            correct = (not refused) and keywords_ok(res.answer, t["keywords"])
        rows.append({
            "ID": t["id"], "Type": t["type"], "Question": t["question"],
            "Expected": t["expected"], "Actual": res.answer.replace("\n", " "),
            "Top score": round(res.hits[0].score, 3) if res.hits else 0,
            "LLM called": res.llm_called,
            "Correct & grounded": "Yes" if correct else "NO - review",
        })
        print(f'{t["id"]} [{rows[-1]["Correct & grounded"]}] {t["question"]}')

    out = pd.DataFrame(rows)
    out.to_csv("test_report.csv", index=False)
    acc = (out["Correct & grounded"] == "Yes").mean()
    by_type = out.groupby("Type")["Correct & grounded"].apply(lambda s: f"{(s=='Yes').sum()}/{len(s)}")

    md = ["# Test Report", "",
          f"- Dataset: `{a.data}` ({stats['raw_rows']} raw -> {stats['clean_rows']} clean records)",
          f"- Embeddings: all-MiniLM-L6-v2 | Index: FAISS (cosine) | top-k={a.k} | min similarity={a.min_score}",
          f"- LLM: {a.provider} / {model} (temperature 0)",
          f"- **Overall: {int((out['Correct & grounded']=='Yes').sum())}/{len(out)} ({acc:.0%})**",
          "- By type: " + ", ".join(f"{k}: {v}" for k, v in by_type.items()), "",
          "| ID | Type | Question | Expected | Actual | Top sim. | LLM called | Correct & grounded |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        esc = lambda s: str(s).replace("|", "\\|")
        md.append(f"| {r['ID']} | {r['Type']} | {esc(r['Question'])} | {esc(r['Expected'])} | "
                  f"{esc(r['Actual'])} | {r['Top score']} | {r['LLM called']} | {r['Correct & grounded']} |")
    md += ["", "_Automatic check = expected keywords present (in-dataset) or exact refusal sentence "
           "(out-of-dataset). Manually review any row marked NO._"]
    open("test_report.md", "w", encoding="utf-8").write("\n".join(md))
    print(f"\nOverall {acc:.0%}. Wrote test_report.md and test_report.csv")


if __name__ == "__main__":
    main()
