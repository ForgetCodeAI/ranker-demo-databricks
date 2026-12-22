"""Fixed metrics. Score one list at a time and weight every search equally."""
import numpy as np

from ranker_demo.data import GROUP_SIZE, load


def ndcg_at_5(labels, scores) -> float:
    labels = np.asarray(labels, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if labels.shape != scores.shape or labels.ndim != 1 or not len(labels):
        raise ValueError("Expected matching nonempty label and score vectors")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    y = labels.reshape(-1, GROUP_SIZE)
    order = np.argsort(-scores.reshape(y.shape), axis=1, kind="stable")
    ranked = np.take_along_axis(y, order, axis=1)
    ideal = np.sort(y, axis=1)[:, ::-1]
    discounts = 1 / np.log2(np.arange(2, 7))

    def dcg(items):
        return (np.exp2(items[:, :5]) - 1) @ discounts

    best = dcg(ideal)
    per_query = np.divide(dcg(ranked), best, out=np.zeros_like(best), where=best > 0)
    return float(per_query.mean())


def evaluate(model, split="validation") -> dict[str, float]:
    batch = load(split)
    scores = model.predict(batch.x, num_threads=2)
    return {"ndcg_at_5": ndcg_at_5(batch.y, scores),
            "text_match_ndcg_at_5": ndcg_at_5(batch.y, batch.x[:, 0])}
