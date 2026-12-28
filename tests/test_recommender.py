import pandas as pd
import pytest

from nexus_intelligence.data.synthetic import generate_demo_data
from nexus_intelligence.features.text import build_content_matrix
from nexus_intelligence.recommendations.content_based import recommend_for_user
from nexus_intelligence.evaluation.metrics import precision_at_k, recall_at_k


def test_synthetic_data_is_reproducible():
    a = generate_demo_data(seed=7)
    b = generate_demo_data(seed=7)
    for left, right in zip(a, b):
        pd.testing.assert_frame_equal(left, right)


def test_recommendations_exclude_seen_items():
    users, items, events = generate_demo_data(seed=11)
    _, matrix = build_content_matrix(items)
    user_id = users.iloc[0].user_id
    result = recommend_for_user(user_id, items, events, matrix, top_k=5)
    seen = set(events.loc[events.user_id == user_id, "item_id"])
    assert len(result) <= 5
    assert not (set(result.item_id) & seen)


def test_metric_values():
    ranked, relevant = ["a", "b", "c", "d"], {"b", "d"}
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 2) == 0.5


def test_metric_rejects_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, 0)


def test_recommendations_exclude_negative_and_positive_seen_items():
    users, items, events = generate_demo_data(seed=19)
    user_id = None
    user_events = None
    for candidate_id, group in events.groupby("user_id"):
        if (group.rating > 0).any() and (group.rating == 0).any():
            user_id = candidate_id
            user_events = group.copy()
            break
    assert user_id is not None, "Synthetic fixture should include mixed explicit feedback."
    positive_id = user_events.loc[user_events.rating > 0, "item_id"].iloc[0]
    negative_id = user_events.loc[user_events.rating == 0, "item_id"].iloc[0]
    _, matrix = build_content_matrix(items)
    result = recommend_for_user(user_id, items, user_events, matrix, top_k=len(items))
    assert positive_id not in set(result.item_id)
    assert negative_id not in set(result.item_id)


def test_session_feedback_is_applied_without_mutating_original_data():
    from nexus_intelligence.recommendations.feedback import apply_session_feedback

    original = pd.DataFrame(
        [
            {"user_id": "u1", "item_id": "a", "rating": 5},
            {"user_id": "u1", "item_id": "b", "rating": 0},
            {"user_id": "u2", "item_id": "a", "rating": 4},
        ]
    )
    updated = apply_session_feedback(original, "u1", {"b": 5, "c": 0})

    assert len(original) == 3
    assert len(updated) == 4
    assert updated.loc[
        (updated.user_id == "u1") & (updated.item_id == "b"), "rating"
    ].iloc[0] == 5
    assert ((updated.user_id == "u1") & (updated.item_id == "c")).any()
    assert ((updated.user_id == "u2") & (updated.item_id == "a")).any()


def test_session_feedback_rejects_invalid_rating():
    from nexus_intelligence.recommendations.feedback import apply_session_feedback

    original = pd.DataFrame(
        [{"user_id": "u1", "item_id": "a", "rating": 5}]
    )
    with pytest.raises(ValueError):
        apply_session_feedback(original, "u1", {"b": 9})
