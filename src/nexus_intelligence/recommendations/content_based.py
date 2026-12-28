"""Content-based recommendations from explicit positive interactions."""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def recommend_for_user(user_id, items, interactions, item_matrix, top_k=5):
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if len(items) != item_matrix.shape[0]:
        raise ValueError("Item matrix rows must match the items table.")
    required_items = {"item_id", "title", "topic", "description"}
    required_events = {"user_id", "item_id", "rating"}
    if not required_items.issubset(items.columns):
        raise ValueError("Items table is missing required columns.")
    if not required_events.issubset(interactions.columns):
        raise ValueError("Interactions table is missing required columns.")

    user_events = interactions[interactions.user_id == user_id]
    events = user_events[user_events.rating > 0]
    liked_ids = set(events.item_id)
    seen_ids = set(user_events.item_id)
    columns = ["item_id", "title", "topic", "score", "reason"]
    if not liked_ids:
        return pd.DataFrame(columns=columns)

    positions = {item_id: i for i, item_id in enumerate(items.item_id)}
    liked_positions = [positions[item] for item in liked_ids if item in positions]
    if not liked_positions:
        return pd.DataFrame(columns=columns)

    profile = np.asarray(item_matrix[liked_positions].mean(axis=0))
    scores = cosine_similarity(profile, item_matrix).ravel()
    # Never recommend an item the user has already rated, including negative ratings.
    candidates = items.loc[~items.item_id.isin(seen_ids)].copy()
    candidates["_score"] = [scores[i] for i in candidates.index]
    candidates = candidates.sort_values(["_score", "item_id"], ascending=[False, True]).head(top_k)

    liked_topics = sorted(items.loc[items.item_id.isin(liked_ids), "topic"].dropna().unique())
    reason = "Similar in subject matter to content explicitly liked: " + ", ".join(liked_topics[:3])
    candidates["score"] = candidates["_score"].astype(float)
    candidates["reason"] = reason
    return candidates[columns].reset_index(drop=True)
