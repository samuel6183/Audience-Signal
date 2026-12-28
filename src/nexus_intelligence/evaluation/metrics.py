"""Simple ranking metrics."""
def precision_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if k < 1:
        raise ValueError("k must be at least 1.")
    top = recommended[:k]
    return sum(item in relevant for item in top) / len(top) if top else 0.0


def recall_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if k < 1:
        raise ValueError("k must be at least 1.")
    if not relevant:
        return 0.0
    return sum(item in relevant for item in recommended[:k]) / len(relevant)
