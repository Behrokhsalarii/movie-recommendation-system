"""Interactive, explainable demo for the fitted recommender."""

from __future__ import annotations

import streamlit as st

from recsys.service import load_bundle, recommendation_payload, similar_payload

st.set_page_config(page_title="Movie Recommender Lab", page_icon="🎬", layout="wide")


@st.cache_resource
def get_bundle():
    return load_bundle()


st.title("🎬 Context-aware Movie Recommender Lab")
st.caption(
    "Real MovieLens-100k interactions · validation-selected model · explainable top-k results"
)

bundle = get_bundle()
models = sorted(bundle["models"])
with st.sidebar:
    st.header("Experiment controls")
    model_name = st.selectbox("Recommender", models, index=models.index(bundle["production_model"]))
    k = st.slider("Recommendations", min_value=3, max_value=20, value=10)
    user_id = st.number_input(
        "User ID (0 = new user)", min_value=0, max_value=100000, value=1, step=1
    )
    st.info(
        "User 0 simulates a new user. Seen movies are excluded; unknown users use a safe fallback."
    )

payload = recommendation_payload(bundle, int(user_id), k=k, model_name=model_name)
left, right = st.columns([1, 2])
with left:
    st.metric("Strategy", payload["strategy"].replace("_", " "))
    st.metric("Observed interactions", payload["activity"])
    st.metric("Cold start", "Yes" if payload["cold_start"] else "No")
    st.write("**Available models**")
    st.write(", ".join(models))
with right:
    st.subheader("Recommended movies")
    for item in payload["recommendations"]:
        with st.container(border=True):
            st.write(f"**{item['rank']}. {item['title']}**")
            st.write(f"Score: {item['score']:.4f} · Item ID: {item['item_id']}")
            if item["component_ranks"]:
                st.caption(
                    "Component ranks: "
                    + ", ".join(
                        f"{key}={value:.3f}" for key, value in item["component_ranks"].items()
                    )
                )

st.divider()
with st.expander("Similar-item explorer"):
    item_id = st.number_input("Movie ID", min_value=1, max_value=100000, value=50, step=1)
    similar_model = st.selectbox("Similarity model", ["content", "item_knn"])
    if st.button("Find similar movies"):
        similar = similar_payload(bundle, int(item_id), k=5, model_name=similar_model)
        for movie in similar["similar_items"]:
            st.write(f"• {movie['title']} (ID {movie['item_id']})")

st.caption(
    "Offline metrics are research evidence, not a guarantee of online engagement or revenue. See the technical report and business case."
)
