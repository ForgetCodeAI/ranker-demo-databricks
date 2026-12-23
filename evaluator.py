import numpy as np

def make_data():
  """Generate 100 queries with 10 documents each and graded relevance."""
  rng = np.random.default_rng(42)
  qid = np.repeat(np.arange(100), 10)
  features = rng.normal(size=(1000, 4))
  utility = features @ np.array([1.2, -0.8, 0.6, 0.3])
  utility += rng.normal(scale=0.3, size=1000)
  within_query = np.argsort(np.argsort(utility.reshape(100, 10), axis=1), axis=1)
  relevance = np.minimum(within_query // 3, 3).ravel()
  return qid, features, relevance


def evaluate(model):
  """Mean NDCG@10 on the held-out queries."""
  qid, features, relevance = make_data()
  test_rows = qid >= 80
  scores = model.predict(features[test_rows]).reshape(20, 10)
  grades = relevance[test_rows].reshape(20, 10)
  discount = 1.0 / np.log2(np.arange(2, 12))
  order = np.argsort(-scores, axis=1)
  ideal = np.argsort(-grades, axis=1)
  dcg = ((2 ** np.take_along_axis(grades, order, axis=1) - 1) * discount).sum(axis=1)
  idcg = ((2 ** np.take_along_axis(grades, ideal, axis=1) - 1) * discount).sum(axis=1)
  return {"ndcg_at_10": float(np.mean(dcg / idcg))}
