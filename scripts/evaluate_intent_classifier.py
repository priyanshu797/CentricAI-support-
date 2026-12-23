"""
scripts/evaluate_intent_classifier.py
──────────────────────────────────────
Evaluate the trained intent classifier AS THE RAG ACTUALLY USES IT.

Measures *route-level* accuracy: for each test query, does
QueryClassifier.classify() — math regex + trained model + OOS threshold,
the real integration path — send it to the same RAG route the gold intent
implies?

Routes: conversational | calculator | web_search | factual | oos

Usage:  python scripts/evaluate_intent_classifier.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Data" / "data_full.json"
MODEL = ROOT / "app" / "ml" / "router.joblib"

if not MODEL.exists():
    print(f"No trained model at {MODEL}. Train it first:")
    print("    python scripts/train_intent_classifier.py")
    raise SystemExit(1)

bundle = joblib.load(MODEL)
route_map: dict[str, str] = bundle["route_map"]


def expected_route(gold: str) -> str:
    """The RAG route a query with this gold intent SHOULD take."""
    if gold == "calculator":
        return "calculator"            # math tool should handle it
    if gold == "oos":
        return "oos"
    return route_map.get(gold, "factual")


# Use the real integration path (math regex + model + OOS), not a re-implementation.
sys.path.insert(0, str(ROOT))
from app.content_retrieval import QueryClassifier  # noqa: E402

with open(DATA, encoding="utf-8") as f:
    data = json.load(f)

queries: list[str] = []
golds: list[str] = []
for text, gold in data["test"]:           # 4500 in-scope
    queries.append(text)
    golds.append(expected_route(gold))
for text, _ in data["oos_test"]:           # 1000 out-of-scope
    queries.append(text)
    golds.append("oos")

preds = [QueryClassifier.classify(q)["intent"] for q in queries]

# ── Overall route accuracy ────────────────────────────────────────────────────
correct = sum(p == g for p, g in zip(preds, golds))
print(f"RAG route accuracy: {correct}/{len(queries)} = {correct/len(queries):.4f}\n")

# ── Per-route precision / recall / F1 + confusion matrix ──────────────────────
from sklearn.metrics import classification_report, confusion_matrix

routes = sorted(set(golds) | set(preds))
print(classification_report(golds, preds, labels=routes, zero_division=0))

cm = confusion_matrix(golds, preds, labels=routes)
print("confusion matrix  (rows = expected, cols = predicted)")
header = "expect\\pred  " + " ".join(f"{r[:6]:>7s}" for r in routes)
print(header)
for i, r in enumerate(routes):
    print(f"{r:11s} " + " ".join(f"{cm[i, j]:7d}" for j in range(len(routes))))

# ── A few misrouted examples, for intuition ──────────────────────────────────
print("\nSample misroutes (expected -> got | query):")
shown = 0
for q, g, p in zip(queries, golds, preds):
    if g != p and shown < 12:
        print(f"  {g:14s} -> {p:14s} | {q}")
        shown += 1
