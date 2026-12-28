"""NEXUS Intelligence local Streamlit demo."""
from pathlib import Path
import sys
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from nexus_intelligence.data.synthetic import generate_demo_data
from nexus_intelligence.features.text import build_content_matrix
from nexus_intelligence.recommendations.content_based import recommend_for_user

st.set_page_config(page_title="NEXUS Intelligence", page_icon="🧭", layout="wide")
st.title("NEXUS Intelligence")
st.caption("Predictive Audience & Information Intelligence — research MVP")
st.info("Synthetic demo only. No real personal data or social-network connection is used.")

users, items, interactions = generate_demo_data()
_, matrix = build_content_matrix(items)
a, b, c = st.columns(3)
a.metric("Synthetic users", len(users))
b.metric("Content items", len(items))
c.metric("Explicit interactions", len(interactions))

user_id = st.selectbox("Choose a demo profile", users.user_id.tolist())
k = st.slider("Recommendations to show", 3, 10, 5)
result = recommend_for_user(user_id, items, interactions, matrix, top_k=k)
st.subheader("Recommended content")
if result.empty:
    st.warning("No positive interactions are available for this demo profile.")
else:
    st.dataframe(result, use_container_width=True, hide_index=True)
st.subheader("How it works")
st.markdown(
    "1. TF-IDF converts titles, topics and descriptions into numerical text vectors.\n"
    "2. The profile averages content the demo user explicitly liked.\n"
    "3. Cosine similarity ranks unseen items.\n"
    "4. Each recommendation includes a simple explanation.\n\n"
    "Similarity is a relevance signal, not proof of usefulness. This is a baseline, not a production model."
)
