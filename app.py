"""NEXUS Intelligence local Streamlit demo."""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from nexus_intelligence.data.synthetic import generate_demo_data
from nexus_intelligence.features.text import build_content_matrix
from nexus_intelligence.recommendations.content_based import recommend_for_user
from nexus_intelligence.recommendations.feedback import apply_session_feedback

st.set_page_config(page_title="NEXUS Intelligence", page_icon="🧭", layout="wide")
st.title("NEXUS Intelligence")
st.caption("Predictive Audience & Information Intelligence — research MVP")
st.info(
    "Synthetic demonstration only. No real personal data or social-network connection is used. "
    "Feedback is held in Streamlit session memory only; it is not written to a database."
)

users, items, interactions = generate_demo_data(seed=42)
_, matrix = build_content_matrix(items)

if "nexus_session_feedback" not in st.session_state:
    st.session_state["nexus_session_feedback"] = {}

a, b, c = st.columns(3)
a.metric("Synthetic users", len(users))
b.metric("Content items", len(items))
c.metric("Synthetic interactions", len(interactions))

selected_user = st.selectbox("Choose a demo profile", users.user_id.tolist())
top_k = st.slider("Number of recommendations", min_value=3, max_value=10, value=5)
consent = st.checkbox(
    "I agree to use my explicit feedback in this local demo session",
    value=False,
    key="nexus_feedback_consent",
    help="This only controls whether feedback you enter below is used in this temporary demo session.",
)

user_feedback = st.session_state["nexus_session_feedback"].get(selected_user, {})
effective_interactions = (
    apply_session_feedback(interactions, selected_user, user_feedback)
    if consent and user_feedback
    else interactions.copy()
)
user_events = effective_interactions.loc[effective_interactions.user_id == selected_user]
seen_ids = set(user_events.item_id)

available_topics = sorted(items.topic.dropna().unique().tolist())
selected_topics = st.multiselect(
    "Optional topic filter",
    options=available_topics,
    default=[],
    help="Choose topics explicitly. Leaving this empty shows recommendations from all topics.",
)

recommendation_tab, comparison_tab, feedback_tab, method_tab = st.tabs(
    ["Recommendations", "Baseline comparison", "Feedback & privacy", "How NEXUS works"]
)

with recommendation_tab:
    st.subheader("Content recommendations")
    result = recommend_for_user(
        selected_user, items, effective_interactions, matrix, top_k=len(items)
    )
    if result.empty:
        st.warning(
            "This demo profile has no positive ratings yet. A content-based profile cannot be built "
            "until the user explicitly likes at least one item."
        )
    else:
        if selected_topics:
            result = result.loc[result.topic.isin(selected_topics)]
        result = result.head(top_k)
        if result.empty:
            st.info("No unseen recommendations match the selected topics. Clear or broaden the topic filter.")
        else:
            st.dataframe(result, use_container_width=True, hide_index=True)
            st.caption(
                "Scores are cosine-similarity values, not probabilities or guarantees of usefulness. "
                "Recommendations exclude every item this demo profile has already rated."
            )
    with st.expander("View the profile's explicit history"):
        history = user_events.merge(
            items[["item_id", "title", "topic"]], on="item_id", how="left"
        ).sort_values(["rating", "topic"], ascending=[False, True])
        st.dataframe(history, use_container_width=True, hide_index=True)
        st.caption(
            "Positive ratings contribute to the profile. A zero rating means not interested "
            "and excludes that item from future recommendations."
        )

with comparison_tab:
    st.subheader("TF-IDF versus popularity")
    st.write(
        "This is a transparent baseline comparison for the selected synthetic profile. "
        "Popularity counts positive ratings in the original synthetic interaction table; "
        "it is not a trained personal model."
    )
    tfidf_all = recommend_for_user(
        selected_user, items, effective_interactions, matrix, top_k=len(items)
    )
    positive_counts = (
        interactions.loc[interactions.rating > 0]
        .groupby("item_id")
        .size()
        .rename("positive_ratings")
    )
    popularity = items.loc[~items.item_id.isin(seen_ids)].copy()
    popularity = popularity.join(positive_counts, on="item_id")
    popularity["positive_ratings"] = popularity["positive_ratings"].fillna(0).astype(int)
    popularity = popularity.sort_values(
        ["positive_ratings", "item_id"], ascending=[False, True]
    )
    if selected_topics:
        tfidf_all = tfidf_all.loc[tfidf_all.topic.isin(selected_topics)]
        popularity = popularity.loc[popularity.topic.isin(selected_topics)]
    tfidf_top = tfidf_all.head(top_k)
    popularity_top = popularity.head(top_k)
    left, right = st.columns(2)
    with left:
        st.markdown("**TF-IDF personalised ranking**")
        st.dataframe(tfidf_top[["title", "topic", "score"]], use_container_width=True, hide_index=True)
    with right:
        st.markdown("**Popularity ranking**")
        st.dataframe(
            popularity_top[["title", "topic", "positive_ratings"]],
            use_container_width=True,
            hide_index=True,
        )
    overlap = set(tfidf_top.item_id) & set(popularity_top.item_id)
    st.metric("Items appearing in both lists", len(overlap))
    st.caption(
        "This comparison is descriptive, not a formal performance test. Use Notebook 03 and Notebook 07 "
        "for held-out evaluation and multiple metrics. The popularity baseline remains synthetic."
    )

with feedback_tab:
    st.subheader("Explicit feedback controls")
    st.write(
        "Feedback is optional. When consent is enabled, a Like adds a positive rating to this demo profile. "
        "Not interested records a zero rating, so the item is excluded from recommendations. "
        "These changes exist only in this browser session."
    )
    if not consent:
        st.warning("Enable the consent checkbox above before entering feedback. No new feedback will be used while it is off.")
    else:
        with st.form("nexus_feedback_form"):
            feedback_item = st.selectbox(
                "Content item",
                options=items.item_id.tolist(),
                format_func=lambda item_id: items.loc[
                    items.item_id == item_id, "title"
                ].iloc[0],
            )
            feedback_choice = st.radio(
                "Your response",
                options=["Like", "Not interested"],
                horizontal=True,
            )
            submitted = st.form_submit_button("Save feedback for this session")
        if submitted:
            st.session_state["nexus_session_feedback"].setdefault(selected_user, {})[
                feedback_item
            ] = 5 if feedback_choice == "Like" else 0
            st.success("Feedback applied to this demo session. Check the Recommendations tab.")
    current_feedback = st.session_state["nexus_session_feedback"].get(selected_user, {})
    st.metric("Session feedback entries for this profile", len(current_feedback))
    if current_feedback:
        feedback_view = pd.DataFrame(
            [
                {
                    "item_id": item_id,
                    "title": items.loc[items.item_id == item_id, "title"].iloc[0],
                    "response": "Like" if rating > 0 else "Not interested",
                }
                for item_id, rating in current_feedback.items()
            ]
        )
        st.dataframe(feedback_view, use_container_width=True, hide_index=True)
    if st.button("Clear this profile's session feedback"):
        st.session_state["nexus_session_feedback"].pop(selected_user, None)
        st.rerun()
    st.caption(
        "To stop using feedback immediately, untick the consent checkbox above. "
        "Use the clear button to remove this profile's session feedback. "
        "Closing the session also discards session-only state."
    )

with method_tab:
    st.subheader("How the baseline works")
    st.markdown(
        "1. **Content representation:** TF-IDF converts titles, topics and descriptions into numerical text vectors.\n"
        "2. **Explicit preference:** the profile averages vectors for items the demo user positively rated.\n"
        "3. **Ranking:** cosine similarity scores unseen catalogue items against that profile.\n"
        "4. **Feedback:** an opted-in Like can update the temporary profile; Not interested excludes that item.\n"
        "5. **Explanation:** each recommendation states which previously liked topics informed the match.\n\n"
        "Topic filters are direct choices made in this interface. They are not inferred from demographics, "
        "political beliefs, private messages or off-platform behaviour."
    )
    st.warning(
        "This is a research MVP, not a production service. It has no account system, persistent preference store, "
        "real API integration, production security controls or validated real-world recommendation quality. "
        "The session controls are a demonstration, not a complete legal consent-management system."
    )
