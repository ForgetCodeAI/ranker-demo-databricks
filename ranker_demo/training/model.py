"""Train a LambdaMART ranker on complete queries using the native CPU API."""
import lightgbm as lgb

from ranker_demo.data import FEATURES, load


def train(rate_scale=1.0) -> lgb.Booster:
    """Scale the learning rate within safe bounds for numeric search."""
    learning_rate = 0.06 * min(3.0, max(0.1, rate_scale))
    train_set = load("train")
    data = lgb.Dataset(train_set.x, label=train_set.y, group=train_set.groups,
                       feature_name=list(FEATURES))
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [5],
        "learning_rate": learning_rate,
        "num_leaves": 15,
        "min_data_in_leaf": 30,
        "num_threads": 2,
        "deterministic": True,
        "force_col_wise": True,
        "seed": 42,
        "verbosity": -1,
    }
    return lgb.train(params, data, num_boost_round=60)
