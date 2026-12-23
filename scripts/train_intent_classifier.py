"""
scripts/train_intent_classifier.py
────────────────────────────────────
Train the intent / routing classifier for CentrixSupport's RAG router.

Dataset: Data/data_full.json  (CLINC150-OOS format)
  train       15 000 in-scope (100 per intent × 150 intents)
  val          3 000 in-scope (30 per intent)
  test         4 500 in-scope (30 per intent)
  oos_train       100 oos
  oos_val         100 oos
  oos_test      1 000 oos
  domains.json maps the 150 intents → 10 domains (15 each)

Model: TF-IDF (word 1-2 + char_wb 3-5) + multinomial LogisticRegression,
       trained on the 150 in-scope intents only. OOS is detected by
       thresholding the max predicted probability; the threshold is tuned on
       (in-scope val + oos_val) to maximise OOS F1.

Output: app/ml/router.joblib  (vectorizer, classifier, label list, threshold,
        intent→route map, metrics).

Run:    python scripts/train_intent_classifier.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import FeatureUnion

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
OUT_PATH = ROOT / "app" / "ml" / "router.joblib"

# ── intent → RAG route mapping ───────────────────────────────────────────────
# Routes the existing run() pipeline branches on:
#   conversational | calculator | web_search | factual | oos
# (calculator is handled by the regex pre-check in QueryClassifier; the ML
#  model only ever emits conversational | web_search | factual | oos.)
DOMAIN_ROUTE = {
    "small_talk": "conversational",
    "meta": "conversational",
    "banking": "factual",
    "credit_cards": "factual",
    "kitchen_and_dining": "factual",
    "home": "factual",
    "auto_and_commute": "factual",
    "travel": "factual",
    "utility": "factual",
    "work": "factual",
}
# Live / temporal intents that should go to web search instead of the default
# factual (retrieval/LLM) route. Only intents that actually exist in the
# dataset are used, so extra guesses here are harmless.
WEB_SEARCH_INTENTS = {
    "weather",
    "traffic",
    "current_location",
    "flight_status",
}


def load_split(data: dict, split: str) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    for text, label in data[split]:
        texts.append(text)
        labels.append(label)
    return texts, labels


def build_route_map(labels: list[str], domains: dict) -> dict[str, str]:
    """intent → route, using domains.json (domain → [intents])."""
    intent2domain: dict[str, str] = {}
    for domain, intents in domains.items():
        for intent in intents:
            intent2domain[intent] = domain
    route_map: dict[str, str] = {}
    for label in labels:
        if label == "oos":
            route_map[label] = "oos"
        elif label in WEB_SEARCH_INTENTS:
            route_map[label] = "web_search"
        else:
            route_map[label] = DOMAIN_ROUTE.get(intent2domain.get(label, ""), "factual")
    return route_map


def make_vectorizer() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), min_df=2, max_features=50000,
            sublinear_tf=True, lowercase=True, strip_accents="unicode",
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=20000,
            sublinear_tf=True, lowercase=True,
        )),
    ])


def best_oos_threshold(maxp: np.ndarray, is_inscope: np.ndarray) -> tuple[float, dict]:
    """Pick the max-prob threshold maximising OOS F1.

    A query is predicted OOS when max(predict_proba) < threshold.
    is_inscope[i] is True for in-scope examples, False for OOS.
    """
    best_t, best_f1, best = 0.0, -1.0, {}
    for t in np.linspace(0.05, 0.95, 91):
        pred_oos = maxp < t
        tp = int((pred_oos & ~is_inscope).sum())
        fp = int((pred_oos & is_inscope).sum())
        fn = int((~pred_oos & ~is_inscope).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if f1 > best_f1:
            best_f1, best_t, best = f1, float(t), {
                "threshold": float(t),
                "oos_precision": prec, "oos_recall": rec, "oos_f1": f1,
            }
    return best_t, best


def main() -> int:
    with open(DATA_DIR / "data_full.json", encoding="utf-8") as f:
        data = json.load(f)
    with open(DATA_DIR / "domains.json", encoding="utf-8") as f:
        domains = json.load(f)

    X_train, y_train = load_split(data, "train")
    # train the classifier on in-scope intents only
    X_train = [t for t, l in zip(X_train, y_train) if l != "oos"]
    y_train = [l for l in y_train if l != "oos"]
    X_val, y_val = load_split(data, "val")
    X_test, y_test = load_split(data, "test")
    X_oos_val, _ = load_split(data, "oos_val")
    X_oos_test, _ = load_split(data, "oos_test")

    labels = sorted(set(y_train))
    print(f"train(in-scope)={len(X_train)} val={len(X_val)} test={len(X_test)} "
          f"oos_val={len(X_oos_val)} oos_test={len(X_oos_test)} intents={len(labels)}")

    t0 = time.perf_counter()
    vec = make_vectorizer()
    Xtr = vec.fit_transform(X_train)
    clf = LogisticRegression(max_iter=2000, C=10.0, solver="lbfgs", n_jobs=-1)
    clf.fit(Xtr, y_train)
    print(f"trained in {time.perf_counter() - t0:.1f}s")

    # ── In-scope accuracy ────────────────────────────────────────────────────
    acc_val = accuracy_score(y_val, clf.predict(vec.transform(X_val)))
    acc_test = accuracy_score(y_test, clf.predict(vec.transform(X_test)))
    print(f"in-scope accuracy:  val={acc_val:.4f}  test={acc_test:.4f}")

    # ── OOS threshold tuning on (in-scope val + oos_val) ─────────────────────
    X_thr = vec.transform(X_val + X_oos_val)
    maxp_thr = clf.predict_proba(X_thr).max(axis=1)
    is_inscope_thr = np.array([True] * len(X_val) + [False] * len(X_oos_val))
    threshold, _ = best_oos_threshold(maxp_thr, is_inscope_thr)
    # report tuning-set oos stats
    pred_oos_thr = maxp_thr < threshold
    tp = int((pred_oos_thr & ~is_inscope_thr).sum())
    fp = int((pred_oos_thr & is_inscope_thr).sum())
    fn = int((~pred_oos_thr & ~is_inscope_thr).sum())
    tprec = tp / (tp + fp) if (tp + fp) else 0.0
    trec = tp / (tp + fn) if (tp + fn) else 0.0
    tf1 = 2 * tprec * trec / (tprec + trec) if (tprec + trec) else 0.0
    print(f"oos threshold={threshold:.3f}  (tune) "
          f"prec={tprec:.3f} rec={trec:.3f} f1={tf1:.3f}")

    # ── OOS evaluation on (in-scope test + oos_test) ──────────────────────────
    X_eval = vec.transform(X_test + X_oos_test)
    maxp_eval = clf.predict_proba(X_eval).max(axis=1)
    is_inscope_eval = np.array([True] * len(X_test) + [False] * len(X_oos_test))
    pred_oos = maxp_eval < threshold
    tp = int((pred_oos & ~is_inscope_eval).sum())
    fp = int((pred_oos & ~is_inscope_eval).sum() if False else (pred_oos & is_inscope_eval).sum())
    fn = int((~pred_oos & ~is_inscope_eval).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    accepted_correct = int((~pred_oos & is_inscope_eval).sum())
    print(f"oos (test): prec={prec:.3f} rec={rec:.3f} f1={f1:.3f}  "
          f"in-scope accepted&correct={accepted_correct}/{len(X_test)}")

    bundle = {
        "version": 1,
        "vectorizer": vec,
        "classifier": clf,
        "labels": labels,
        "threshold": threshold,
        "route_map": build_route_map(labels, domains),
        "domain_route": DOMAIN_ROUTE,
        "web_search_intents": sorted(WEB_SEARCH_INTENTS),
        "metrics": {
            "in_scope_val_acc": float(acc_val),
            "in_scope_test_acc": float(acc_test),
            "oos_threshold": float(threshold),
            "oos_test_precision": float(prec),
            "oos_test_recall": float(rec),
            "oos_test_f1": float(f1),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUT_PATH, compress=3)
    print(f"saved → {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
