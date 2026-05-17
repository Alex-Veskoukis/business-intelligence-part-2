from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from recommender_core import (
    evaluate_rating_prediction,
    fit_content_model,
    prepare_movies,
    ranking_metrics_at_k,
    recommend_for_user,
    save_artifacts,
    split_train_test_by_user,
    train_matrix_factorization,
)


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "ml-latest-small"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_TABLE_DIR = ROOT / "outputs" / "tables"
OUTPUT_FIGURE_DIR = ROOT / "outputs" / "figures"
MODEL_DIR = ROOT / "outputs" / "model"

CF_WEIGHT = 0.65
TOP_K = 10


def make_directories() -> None:
    for directory in [
        PROCESSED_DIR,
        OUTPUT_TABLE_DIR,
        OUTPUT_FIGURE_DIR,
        MODEL_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    ratings_path = RAW_DIR / "ratings.csv"
    movies_path = RAW_DIR / "movies.csv"

    if not ratings_path.exists() or not movies_path.exists():
        raise FileNotFoundError(
            "The MovieLens files were not found. "
            "Run this first: python src/01_download_data.py"
        )

    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)

    movies = prepare_movies(movies)

    ratings = ratings.dropna(subset=["userId", "movieId", "rating"])

    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)

    ratings = ratings[
        (ratings["rating"] >= 0.5)
        & (ratings["rating"] <= 5.0)
    ].copy()

    ratings = ratings.drop_duplicates(
        subset=["userId", "movieId"],
        keep="last",
    )

    movies = movies.dropna(subset=["movieId", "title", "genres"])
    movies["movieId"] = movies["movieId"].astype(int)

    movies = movies.drop_duplicates(
        subset=["movieId"],
        keep="first",
    )

    valid_movie_ids = set(movies["movieId"])
    ratings = ratings[ratings["movieId"].isin(valid_movie_ids)].copy()

    return ratings, movies


def save_dataset_summary(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
) -> None:
    summary_rows = [
        {
            "item": "Number of ratings",
            "value": len(ratings),
        },
        {
            "item": "Number of users",
            "value": ratings["userId"].nunique(),
        },
        {
            "item": "Number of movies",
            "value": movies["movieId"].nunique(),
        },
        {
            "item": "Minimum rating",
            "value": ratings["rating"].min(),
        },
        {
            "item": "Maximum rating",
            "value": ratings["rating"].max(),
        },
        {
            "item": "Mean rating",
            "value": round(ratings["rating"].mean(), 3),
        },
        {
            "item": "Missing ratings after cleaning",
            "value": int(ratings["rating"].isna().sum()),
        },
    ]

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT_TABLE_DIR / "dataset_summary.csv",
        index=False,
    )


def save_figures(
    ratings: pd.DataFrame,
    metrics: pd.DataFrame,
    ranking: pd.DataFrame,
) -> None:
    plt.figure(figsize=(8, 5))
    ratings["rating"].value_counts().sort_index().plot(kind="bar")
    plt.title("MovieLens rating distribution")
    plt.xlabel("Rating")
    plt.ylabel("Number of ratings")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_FIGURE_DIR / "rating_distribution.png",
        dpi=150,
    )
    plt.close()

    rmse_mae = metrics.set_index("model")[["RMSE", "MAE"]]

    plt.figure(figsize=(8, 5))
    rmse_mae.plot(kind="bar")
    plt.title("Rating prediction error by model")
    plt.xlabel("Model")
    plt.ylabel("Error")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_FIGURE_DIR / "rmse_mae_comparison.png",
        dpi=150,
    )
    plt.close()

    ranking_cols = [
        f"Precision@{TOP_K}",
        f"Recall@{TOP_K}",
        f"F1@{TOP_K}",
    ]

    ranking_plot = ranking.set_index("model")[ranking_cols]

    plt.figure(figsize=(8, 5))
    ranking_plot.plot(kind="bar")
    plt.title(f"Top-{TOP_K} recommendation quality by model")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_FIGURE_DIR / f"ranking_metrics_at_{TOP_K}.png",
        dpi=150,
    )
    plt.close()


def main() -> None:
    make_directories()

    ratings, movies = load_data()

    save_dataset_summary(ratings, movies)

    train, test = split_train_test_by_user(
        ratings,
        test_fraction=0.2,
        random_state=42,
    )

    train.to_csv(
        PROCESSED_DIR / "ratings_train.csv",
        index=False,
    )

    test.to_csv(
        PROCESSED_DIR / "ratings_test.csv",
        index=False,
    )

    movies.to_csv(
        PROCESSED_DIR / "movies_clean.csv",
        index=False,
    )

    print("Training collaborative filtering model...")
    cf_model = train_matrix_factorization(train)

    print("Training content-based model...")
    content_model = fit_content_model(train, movies)

    print("Evaluating rating prediction...")
    rating_metrics = evaluate_rating_prediction(
        test,
        cf_model,
        content_model,
        cf_weight=CF_WEIGHT,
    )

    rating_metrics.to_csv(
        OUTPUT_TABLE_DIR / "rating_prediction_metrics.csv",
        index=False,
    )

    print("Evaluating top-K recommendation quality...")

    ranking_rows = []

    for model_name in [
        "Content-based",
        "Collaborative filtering",
        "Hybrid",
    ]:
        ranking_rows.append(
            ranking_metrics_at_k(
                train=train,
                test=test,
                movies=movies,
                cf_model=cf_model,
                content_model=content_model,
                model_name=model_name,
                k=TOP_K,
                cf_weight=CF_WEIGHT,
            )
        )

    ranking_metrics = pd.DataFrame(ranking_rows)

    ranking_metrics.to_csv(
        OUTPUT_TABLE_DIR / f"ranking_metrics_at_{TOP_K}.csv",
        index=False,
    )

    representative_users = [
        int(train["userId"].min()),
        int(train["userId"].median()),
        int(train["userId"].max()),
    ]

    for user_id in representative_users:
        recommendations = recommend_for_user(
            user_id=user_id,
            train=train,
            movies=movies,
            cf_model=cf_model,
            content_model=content_model,
            top_n=10,
            cf_weight=CF_WEIGHT,
        )

        recommendations.to_csv(
            OUTPUT_TABLE_DIR / f"recommendations_user_{user_id}.csv",
            index=False,
        )

    save_figures(
        ratings,
        rating_metrics,
        ranking_metrics,
    )

    artifacts = {
        "ratings": ratings,
        "train": train,
        "test": test,
        "movies": movies,
        "cf_model": cf_model,
        "content_model": content_model,
        "cf_weight": CF_WEIGHT,
        "top_k": TOP_K,
    }

    save_artifacts(
        MODEL_DIR / "recommender_artifacts.pkl",
        artifacts,
    )

    print("\nFinished.")
    print(f"Tables saved in: {OUTPUT_TABLE_DIR}")
    print(f"Figures saved in: {OUTPUT_FIGURE_DIR}")
    print(f"Model saved in: {MODEL_DIR / 'recommender_artifacts.pkl'}")

    print("\nRating prediction metrics:")
    print(rating_metrics)

    print(f"\nRanking metrics at K={TOP_K}:")
    print(ranking_metrics)


if __name__ == "__main__":
    main()
