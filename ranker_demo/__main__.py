"""Run the demo and verify the model on disk."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from ranker_demo.data import FEATURES, GROUP_SIZE, SPLITS, load
from ranker_demo.metrics import evaluate
from ranker_demo.training.model import train


def run(output: Path) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = train()
    path = output / "ranker.txt"
    model.save_model(str(path))
    restored = lgb.Booster(model_file=str(path))
    if restored.feature_name() != list(FEATURES):
        raise ValueError("Unexpected feature order")
    test = load("test")
    scores = restored.predict(test.x, num_threads=2)
    np.testing.assert_allclose(scores, model.predict(test.x, num_threads=2),
                               rtol=0, atol=1e-12)
    best = np.argsort(-scores[:GROUP_SIZE], kind="stable")[:5]
    report = {
        "queries": {name: b - a for name, (a, b) in SPLITS.items()},
        "validation": evaluate(restored),
        "test": evaluate(restored, "test"),
        "example_query_id": SPLITS["test"][0],
        "top_5": [{"product_id": int(test.products[i]), "score": float(scores[i]),
                   "relevance": int(test.y[i])} for i in best],
        "reload_verified": True,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n",
                                         encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2))


if __name__ == "__main__":
    main()
