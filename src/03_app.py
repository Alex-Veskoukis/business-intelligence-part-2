from __future__ import annotations

from pathlib import Path

import streamlit as st

from recommender_core import load_artifacts, recommend_for_user


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = ROOT / "outputs" / "model" / "recommender_artifacts.pkl"


@st.cache_resource
def load_model_artifacts() -> dict:
    return load_artifacts(ARTIFACT_PATH)


def main() -> None:
    st.set_page_config(
        page_title="Hybrid Movie Recommendation System",
        layout="wide",
    )

    st.title("Hybrid Movie Recommendation System")

    st.write(
        "This application recommends movies using a hybrid model. "
        "The hybrid score combines content-based recommendations "
        "and collaborative filtering recommendations."
    )

    if not ARTIFACT_PATH.exists():
        st.error(
            "Model file not found. "
            "Run this first: python src/02_train_evaluate.py"
        )
        st.stop()

    artifacts = load_model_artifacts()

    train = artifacts["train"]
    movies = artifacts["movies"]
    cf_model = artifacts["cf_model"]
    content_model = artifacts["content_model"]
    cf_weight = artifacts["cf_weight"]

    users = sorted(train["userId"].unique())

    selected_user = st.selectbox(
        "Select a representative user",
        users,
        index=0,
    )

    top_n = st.slider(
        "Number of recommendations",
        min_value=5,
        max_value=20,
        value=10,
        step=1,
    )

    st.subheader("Movies already rated by this user")

    rated = (
        train[train["userId"] == selected_user]
        .merge(
            movies[["movieId", "title", "genres"]],
            on="movieId",
            how="left",
        )
        .sort_values("rating", ascending=False)
        .head(20)
    )

    st.dataframe(
        rated[["movieId", "title", "genres", "rating"]],
        use_container_width=True,
    )

    st.subheader("Recommended new movies")

    recommendations = recommend_for_user(
        user_id=int(selected_user),
        train=train,
        movies=movies,
        cf_model=cf_model,
        content_model=content_model,
        top_n=int(top_n),
        cf_weight=float(cf_weight),
    )

    display = recommendations.copy()

    for column in [
        "content_score",
        "collaborative_score",
        "hybrid_score",
    ]:
        display[column] = display[column].round(3)

    st.dataframe(
        display,
        use_container_width=True,
    )

    st.subheader("How to read the scores")

    st.write(
        "content_score measures similarity to the user's preferred genres. "
        "collaborative_score is learned from rating patterns across users. "
        "hybrid_score is the final score used for ranking."
    )


if __name__ == "__main__":
    main()
