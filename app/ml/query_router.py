"""
app/ml/query_router.py
──────────────────────
Loads the trained intent classifier (app/ml/router.joblib) and maps a user
query to a RAG route + fine-grained intent + confidence.

Public API
    get_router() -> QueryRouter | None   (cached; None if no model file)
    QueryRouter.predict(query) -> dict
        {
          "raw_intent": str,    # one of the 150 CLINC150 in-scope intents
          "confidence": float,   # max predicted probability
          "is_oos": bool,         # True when confidence < tuned threshold
          "route": str,           # conversational | web_search | factual | oos
        }

Everything degrades gracefully: if the model file is missing or fails to
load, get_router() returns None and QueryClassifier falls back to keywords.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import joblib

logger = logging.getLogger(__name__)

_MODEL_PATH = Path(__file__).resolve().parent / "router.joblib"


class QueryRouter:
    """Thin inference wrapper around the trained TF-IDF + LogisticRegression."""

    def __init__(self, bundle: dict) -> None:
        self._vec = bundle["vectorizer"]
        self._clf = bundle["classifier"]
        self._labels: list[str] = bundle["labels"]
        self._threshold = float(bundle["threshold"])
        self._route_map: dict[str, str] = bundle["route_map"]

    def predict(self, query: str) -> dict:
        probs = self._clf.predict_proba(self._vec.transform([query]))[0]
        idx = int(probs.argmax())
        raw_intent = self._labels[idx]
        confidence = float(probs[idx])
        is_oos = confidence < self._threshold
        route = "oos" if is_oos else self._route_map.get(raw_intent, "factual")
        return {
            "raw_intent": raw_intent,
            "confidence": confidence,
            "is_oos": is_oos,
            "route": route,
        }


@lru_cache(maxsize=1)
def get_router() -> QueryRouter | None:
    """Return the trained router, or None if unavailable (cached)."""
    if not _MODEL_PATH.exists():
        logger.debug("query_router: %s not found — using keyword fallback", _MODEL_PATH)
        return None
    try:
        bundle = joblib.load(_MODEL_PATH)
        logger.info(
            "query_router: loaded intent model (threshold=%.3f, "
            "test_acc=%.4f)",
            float(bundle.get("threshold", 0.0)),
            float(bundle.get("metrics", {}).get("in_scope_test_acc", 0.0)),
        )
        return QueryRouter(bundle)
    except Exception as exc:  # noqa: BLE001
        logger.warning("query_router: failed to load model — keyword fallback: %s", exc)
        return None
