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

st.set_page_config(page_title="NEXUS Intelligence", page_icon="🧭", layout="wide")
st.title("NEXUS Intelligence")
st.caption("Predictive Audience & Information Intelligence — research MVP")
st.info(
    "Synthetic demonstration only. Preferences selected here are temporary for this session. "
    "No real personal data or social-network connection is used."
)

users, items, interactions = generate_demo_data(seed=42)
_, matrix = build_content_matrix(items)

a, b, c = st.columns(3)
a.metric("Synthetic users", len(users))
b.metric("Content items", len(items))
c.metric("Explicit interactions", len(interactions))

selected_user = st.selectbox("Choose a demo profile", users.user_id.tolist())
top_k = st.slider("Number of recommendations", min_value=3, max_value=10, value=5)

user_events = interactions.loc[interactions.user_id == selected_user]
seen_ids = set(user_events.item_id)
available_topics = sorted(items.topic.dropna().unique().tolist())
selected_topics = st.multiselect(
    "Optional topic filter",
    options=available_topics,
    default=[],
    help="Choose topics explicitly. Leaving this empty shows recommendations from all topics.",
)

recommendation_tab, comparison_tab, method_tab = st.tabs(
    ["Recommendations", "Baseline comparison", "How NEXUS works"]
)

with recommendation_tab:
    st.subheader("Content recommendations")
    result = recommend_for_user(selected_user, items, interactions, matrix, top_k=len(items))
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
        st.caption("A positive rating contributes to the profile. A zero rating is not treated as a like.")

with comparison_tab:
    st.subheader("TF-IDF versus popularity")
    st.write(
        "This is a transparent baseline comparison for the selected synthetic profile. "
        "Popularity counts positive ratings in the synthetic interaction table; it is not a trained personal model."
    )
    tfidf_all = recommend_for_user(selected_user, items, interactions, matrix, top_k=len(items))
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
        "for held-out evaluation and multiple metrics. The current demo uses synthetic data."
    )

with method_tab:
    st.subheader("How the baseline works")
    st.markdown(
        "1. **Content representation:** TF-IDF converts titles, topics and descriptions into numerical text vectors.\n"
        "2. **Explicit preference:** the profile averages vectors for items the demo user positively rated.\n"
        "3. **Ranking:** cosine similarity scores unseen catalogue items against that profile.\n"
        "4. **Explanation:** each recommendation states which previously liked topics informed the match.\n\n"
        "Topic filters are direct choices made in this interface. They are not inferred from demographics, "
        "political beliefs, private messages or off-platform behaviour."
    )
    st.warning(
        "This is a research MVP, not a production service. It has no account system, persistent preference store, "
        "real API integration, production security controls or validated real-world recommendation quality."
    )
