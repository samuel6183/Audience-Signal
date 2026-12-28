"""Generate synthetic content and explicit interactions for the MVP."""
from __future__ import annotations

import random
import pandas as pd

TOPICS = {
    "personal finance": ["budgeting", "saving regularly", "emergency funds", "managing expenses"],
    "digital payments": ["mobile payments", "payment security", "digital wallets", "fraud awareness"],
    "small business": ["cash flow", "business records", "working capital", "business planning"],
    "economic literacy": ["inflation", "interest rates", "government bonds", "economic indicators"],
    "career learning": ["data skills", "career development", "professional learning", "digital skills"],
}
TEMPLATES = [
    "A practical introduction to {phrase}",
    "Five useful lessons about {phrase}",
    "Understanding {phrase}: a beginner's guide",
    "Common questions about {phrase}",
]


def generate_demo_data(n_users: int = 40, n_items: int = 80, seed: int = 42):
    """Return synthetic users, content items and explicit ratings."""
    if n_users < 1 or n_items < 5:
        raise ValueError("Use at least 1 user and 5 content items.")
    rng = random.Random(seed)
    topics = list(TOPICS)
    users = pd.DataFrame({
        "user_id": [f"demo_user_{i:03d}" for i in range(n_users)],
        "display_name": [f"Demo User {i:03d}" for i in range(n_users)],
    })
    records = []
    for i in range(n_items):
        topic = topics[i % len(topics)]
        phrase = rng.choice(TOPICS[topic])
        records.append({
            "item_id": f"item_{i:03d}",
            "title": rng.choice(TEMPLATES).format(phrase=phrase),
            "topic": topic,
            "description": f"This educational resource explores {phrase}, with practical examples and key concepts in {topic}.",
        })
    items = pd.DataFrame(records)
    events = []
    for user in users.itertuples(index=False):
        preferred = rng.sample(topics, k=2)
        candidates = items.loc[items.topic.isin(preferred), "item_id"].tolist()
        for item_id in rng.sample(candidates, k=min(5, len(candidates))):
            events.append({"user_id": user.user_id, "item_id": item_id, "rating": rng.choice([1, 1, 1, 0])})
    return users, items, pd.DataFrame(events)
