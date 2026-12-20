"""Dense retrieval using the research pipeline's TREC evaluator."""

from __future__ import annotations

import numpy as np
import pytrec_eval


def evaluate_ndcg(
    queries: np.ndarray,
    documents: np.ndarray,
    query_ids: list[str],
    document_ids: list[str],
    qrels: dict[str, dict[str, int]],
    cutoffs: tuple[int, ...] = (1, 10),
) -> dict[str, float]:
    run = {}
    queries = np.asarray(queries, dtype=np.float32)
    documents = np.asarray(documents, dtype=np.float32)
    if not np.isfinite(queries).all() or not np.isfinite(documents).all():
        raise ValueError("non-finite embeddings; check inference and pooling precision")
    index = {key: i for i, key in enumerate(document_ids)}
    for row, query_id in enumerate(query_ids):
        if query_id not in qrels:
            continue
        similarities = queries[row] @ documents.T
        if not np.isfinite(similarities).all():
            raise ValueError("non-finite retrieval similarities; check embedding precision")
        if query_id in index:
            similarities[index[query_id]] = -np.inf
        count = min(100, len(document_ids))
        if not count:
            raise ValueError("retrieval corpus is empty")
        order = np.argpartition(-similarities, count - 1)[:count]
        run[query_id] = {document_ids[i]: float(similarities[i]) for i in order}
    metric = "ndcg_cut." + ",".join(map(str, cutoffs))
    scores = pytrec_eval.RelevanceEvaluator(qrels, {metric}).evaluate(run)
    return {
        f"ndcg@{k}": float(np.mean([v[f"ndcg_cut_{k}"] for v in scores.values()]))
        if scores
        else 0.0
        for k in cutoffs
    }
