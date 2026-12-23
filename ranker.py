from xgboost import XGBRanker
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


def train():
  """Fit on 80 complete queries, reserving 20 queries for evaluation."""
  qid, features, relevance = make_data()
  train_rows = qid < 80
  model = XGBRanker(objective="rank:ndcg", n_estimators=80, max_depth=3, learning_rate=0.1, random_state=42, n_jobs=1)
  model.fit(features[train_rows], relevance[train_rows], qid=qid[train_rows])
  return model


if __name__ == "__main__":
    from evaluator import evaluate
    print(evaluate(train()))
