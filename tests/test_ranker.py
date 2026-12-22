import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ranker_demo.__main__ import run
from ranker_demo.data import CSV, FEATURES, generate, load
from ranker_demo.metrics import ndcg_at_5


class RankerTests(unittest.TestCase):
    def test_reproducible_csv(self):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "generated.csv"
            generate(copy)
            self.assertEqual(copy.read_text(), CSV.read_text())

    def test_complete_disjoint_queries(self):
        seen = set()
        for name, count in [("train", 800), ("validation", 100), ("test", 100)]:
            batch = load(name)
            self.assertEqual(batch.x.shape, (count * 10, len(FEATURES)))
            self.assertEqual(batch.groups.tolist(), [10] * count)
            queries = set(batch.products // 10)
            self.assertEqual(len(queries), count)
            self.assertFalse(queries & seen)
            seen.update(queries)
        self.assertEqual(seen, set(range(1000)))

    def test_broken_group_rejected(self):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "bad.csv"
            copy.write_text(CSV.read_text().replace("\n0,0,", "\n1,0,", 1))
            with self.assertRaisesRegex(ValueError, "ten consecutive"):
                load("train", copy)

    def test_ndcg_per_query_and_cutoff(self):
        labels = [3] + [0] * 9
        perfect = labels
        sixth = [0] + [1] * 5 + [0] * 4
        self.assertAlmostEqual(ndcg_at_5(labels * 2, perfect + sixth), 0.5)
        self.assertAlmostEqual(ndcg_at_5(labels, [1, 2] + [0] * 8), 1 / np.log2(3))
        self.assertEqual(ndcg_at_5([0] * 10, perfect), 0.0)

    def test_end_to_end(self):
        with TemporaryDirectory() as tmp:
            report = run(Path(tmp))
            self.assertTrue(report["reload_verified"])
            self.assertTrue((Path(tmp) / "ranker.txt").is_file())
            self.assertEqual(json.loads((Path(tmp) / "metrics.json").read_text()), report)
            for name in ("validation", "test"):
                result = report[name]
                self.assertGreater(result["ndcg_at_5"], result["text_match_ndcg_at_5"])
                self.assertLessEqual(result["ndcg_at_5"], 1.0)
            products = report["top_5"]
            self.assertEqual(len({p["product_id"] for p in products}), 5)
            self.assertEqual(products, sorted(products, key=lambda p: -p["score"]))


if __name__ == "__main__":
    unittest.main()
