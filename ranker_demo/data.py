"""Generate and load a fixed, query-grouped product search fixture."""
import csv
from pathlib import Path
from random import Random
from typing import NamedTuple

import numpy as np

CSV = Path(__file__).with_name("products.csv")
FEATURES = ("text_match", "category_match", "price_fit", "rating", "popularity")
FIELDS = ("query_id", "product_id", *FEATURES, "relevance")
SPLITS = {"train": (0, 800), "validation": (800, 900), "test": (900, 1000)}
GROUP_SIZE = 10


def generate(path: Path, seed: int = 42) -> None:
    """Generate graded judgments without sorting candidates by the answer."""
    rng = Random(seed)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for qid in range(1000):
            for item in range(GROUP_SIZE):
                text = round(rng.random(), 4)
                category = int(rng.random() < 0.65)
                price = round(rng.random(), 4)
                rating = round(rng.uniform(1, 5), 2)
                popularity = round(rng.random(), 4)
                utility = (
                    1.7 * text + 1.1 * category + 0.8 * price + 0.12 * rating
                    + 0.3 * popularity + 0.5 * text * category + rng.gauss(0, 0.35)
                )
                grade = sum(utility >= threshold for threshold in (2.2, 3.0, 3.8))
                writer.writerow((qid, qid * GROUP_SIZE + item, text, category,
                                 price, rating, popularity, grade))


class Batch(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    products: np.ndarray
    groups: np.ndarray


def load(split: str, path: Path = CSV) -> Batch:
    """Validate ordering before passing contiguous group sizes to LightGBM."""
    start, stop = SPLITS[split]
    with path.open(encoding="utf-8") as stream:
        if stream.readline().strip().split(",") != list(FIELDS):
            raise ValueError("Unexpected CSV columns")
        rows = np.loadtxt(stream, delimiter=",")
    if rows.shape != (10000, len(FIELDS)) or not np.isfinite(rows).all():
        raise ValueError("Expected 10,000 finite product rows")
    if not np.array_equal(rows[:, 0], np.repeat(np.arange(1000), GROUP_SIZE)):
        raise ValueError("Expected ten consecutive products per query")
    if not np.isin(rows[:, -1], [0, 1, 2, 3]).all():
        raise ValueError("Invalid relevance grade")
    batch = rows[start * GROUP_SIZE:stop * GROUP_SIZE]
    return Batch(batch[:, 2:-1].copy(), batch[:, -1].astype(int),
                 batch[:, 1].astype(int), np.full(stop - start, GROUP_SIZE, dtype=int))


if __name__ == "__main__":
    generate(CSV)
