"""Session-only explicit feedback helpers for the NEXUS demo."""
import pandas as pd


def apply_session_feedback(
    interactions: pd.DataFrame,
    user_id: str,
    feedback: dict[str, int],
) -> pd.DataFrame:
    """Return a copy with a demo user's current session feedback applied.

    Ratings above zero mean an explicit like. A rating of zero means
    not interested. This helper does not persist data or mutate its input.
    """
    required = {"user_id", "item_id", "rating"}
    missing = required.difference(interactions.columns)
    if missing:
        raise ValueError(f"Missing interaction columns: {sorted(missing)}")

    if any(rating not in (0, 1, 2, 3, 4, 5) for rating in feedback.values()):
        raise ValueError("Feedback ratings must be integers from 0 to 5.")

    updated = interactions.copy()
    if not feedback:
        return updated

    updated = updated.loc[
        ~((updated["user_id"] == user_id) & (updated["item_id"].isin(feedback)))
    ].copy()
    additions = pd.DataFrame(
        [
            {"user_id": user_id, "item_id": item_id, "rating": rating}
            for item_id, rating in feedback.items()
        ],
        columns=["user_id", "item_id", "rating"],
    )
    return pd.concat([updated, additions], ignore_index=True)
