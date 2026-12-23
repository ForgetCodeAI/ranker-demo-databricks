"""Small CPU example with fixed synthetic training and validation sets."""
import math
import random


def dataset(seed, queries):
    """Each query has eight products. Relevance is graded from 0 to 3."""
    rng = random.Random(seed)
    groups = []
    for _ in range(queries):
        group = []
        for _ in range(8):
            intent, quality, popularity = (rng.random() for _ in range(3))
            keyword = intent + rng.gauss(0, .38)
            semantic = intent + rng.gauss(0, .18)
            utility = .7 * intent + .3 * quality + rng.gauss(0, .08)
            grade = sum(utility >= threshold for threshold in (.32, .55, .74))
            group.append(((keyword, semantic, quality, popularity), grade))
        groups.append(group)
    return groups


def dot(weights, features):
    return sum(w * x for w, x in zip(weights, features))


def fit(groups, size):
    """Minimize pairwise logistic loss by batch gradient descent."""
    pairs = [tuple(x[i] - y[i] for i in range(size)) for group in groups
             for x, a in group for y, b in group if a > b]
    weights = [0.] * size
    for _ in range(60):
        gradient = [0.] * size
        for diff in pairs:
            error = 1 / (1 + math.exp(dot(weights, diff)))
            for i, value in enumerate(diff):
                gradient[i] += error * value
        weights = [w + 2 * g / len(pairs) for w, g in zip(weights, gradient)]
    return weights


def dcg(grades):
    return sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades[:3]))


def ndcg(group, weights):
    ideal = dcg(sorted((grade for _, grade in group), reverse=True))
    ranked = sorted(group, key=lambda item: dot(weights, item[0]), reverse=True)
    return dcg([grade for _, grade in ranked]) / ideal if ideal else 0.


def train(semantic_scale=0.5):
    """Tune the scale of semantic similarity in the pairwise training data."""
    groups = dataset(617, 100)
    scaled = [[((x[0], semantic_scale * x[1], x[2]), y) for x, y in group]
              for group in groups]
    keyword, semantic, quality = fit(scaled, 3)
    return [keyword, semantic_scale * semantic, quality]


def evaluate(model):
    """Keep the same 40 queries and evaluation rule for every model."""
    validation = dataset(829, 40)
    scores = [ndcg(group, model) for group in validation]
    top_hits = sum(max(group, key=lambda pair: dot(model, pair[0]))[1] ==
                   max(y for _, y in group) for group in validation)
    return {"ndcg_at_3": sum(scores) / len(scores), "top_hit_rate": top_hits / len(scores)}
