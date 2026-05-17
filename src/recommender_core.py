from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


RATING_MIN = 0.5
RATING_MAX = 5.0


@dataclass
class MatrixFactorizationModel:
    global_mean: float
    user_to_idx: dict
    item_to_idx: dict
    user_bias: np.ndarray
    item_bias: np.ndarray
    user_factors: np.ndarray
    item_factors: np.ndarray


def clip_ratings(values: np.ndarray) -> np.ndarray:
    return np.clip(values, RATING_MIN, RATING_MAX)


def prepare_movies(movies: pd.DataFrame) -> pd.DataFrame:
    movies = movies.copy()

    movies["genres_clean"] = (
        movies["genres"]
        .fillna("")
        .replace("(no genres listed)", "")
        .str.replace("|", " ", regex=False)
    )

    movies["title"] = movies["title"].fillna("Unknown title")

    return movies


def split_train_test_by_user(
    ratings: pd.DataFrame,
    test_fraction: float = 0.2,
    min_test_items: int = 1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_state)

    train_parts = []
    test_parts = []

    for _, group in ratings.groupby("userId"):
        group = group.sample(frac=1, random_state=random_state)
        n_test = max(min_test_items, int(round(len(group) * test_fraction)))

        if len(group) <= n_test:
            train_parts.append(group)
            continue

        test_index = rng.choice(group.index.to_numpy(), size=n_test, replace=False)
        test_mask = group.index.isin(test_index)

        test_parts.append(group.loc[test_mask])
        train_parts.append(group.loc[~test_mask])

    train = pd.concat(train_parts).reset_index(drop=True)
    test = pd.concat(test_parts).reset_index(drop=True)

    return train, test


def train_matrix_factorization(
    train: pd.DataFrame,
    n_factors: int = 24,
    n_epochs: int = 25,
    learning_rate: float = 0.01,
    regularization: float = 0.04,
    random_state: int = 42,
) -> MatrixFactorizationModel:
    users = sorted(train["userId"].unique())
    items = sorted(train["movieId"].unique())

    user_to_idx = {user_id: pos for pos, user_id in enumerate(users)}
    item_to_idx = {movie_id: pos for pos, movie_id in enumerate(items)}

    rng = np.random.default_rng(random_state)

    user_factors = rng.normal(0, 0.1, size=(len(users), n_factors))
    item_factors = rng.normal(0, 0.1, size=(len(items), n_factors))

    user_bias = np.zeros(len(users))
    item_bias = np.zeros(len(items))

    global_mean = float(train["rating"].mean())

    encoded = train.copy()
    encoded["u"] = encoded["userId"].map(user_to_idx)
    encoded["i"] = encoded["movieId"].map(item_to_idx)

    for epoch in range(n_epochs):
        shuffled = encoded.sample(frac=1, random_state=random_state + epoch)

        for row in shuffled.itertuples(index=False):
            u = int(row.u)
            i = int(row.i)
            rating = float(row.rating)

            prediction = (
                global_mean
                + user_bias[u]
                + item_bias[i]
                + float(np.dot(user_factors[u], item_factors[i]))
            )

            error = rating - prediction

            old_user_factor = user_factors[u].copy()

            user_bias[u] += learning_rate * (error - regularization * user_bias[u])
            item_bias[i] += learning_rate * (error - regularization * item_bias[i])

            user_factors[u] += learning_rate * (
                error * item_factors[i] - regularization * user_factors[u]
            )

            item_factors[i] += learning_rate * (
                error * old_user_factor - regularization * item_factors[i]
            )

    return MatrixFactorizationModel(
        global_mean=global_mean,
        user_to_idx=user_to_idx,
        item_to_idx=item_to_idx,
        user_bias=user_bias,
        item_bias=item_bias,
        user_factors=user_factors,
        item_factors=item_factors,
    )


def fit_content_model(
    train: pd.DataFrame,
    movies: pd.DataFrame,
) -> dict:
    movies = prepare_movies(movies)

    vectorizer = TfidfVectorizer()
    movie_features = vectorizer.fit_transform(movies["genres_clean"])

    movie_id_to_row = {
        movie_id: row
        for row, movie_id in enumerate(movies["movieId"].to_numpy())
    }

    valid_movie_ids = set(movie_id_to_row.keys())

    user_means = train.groupby("userId")["rating"].mean().to_dict()
    global_mean = float(train["rating"].mean())

    user_profiles = {}

    for user_id, group in train.groupby("userId"):
        liked = group[group["rating"] >= 4.0].copy()

        if liked.empty:
            liked = group.sort_values("rating", ascending=False).head(5).copy()

        liked = liked[liked["movieId"].isin(valid_movie_ids)].copy()

        if liked.empty:
            continue

        rows = [movie_id_to_row[movie_id] for movie_id in liked["movieId"]]
        weights = liked["rating"].to_numpy()

        profile = movie_features[rows].multiply(weights[:, None]).sum(axis=0)
        profile = np.asarray(profile).ravel()

        norm = np.linalg.norm(profile)

        if norm > 0:
            profile = profile / norm

        user_profiles[user_id] = profile

    return {
        "movies": movies,
        "vectorizer": vectorizer,
        "movie_features": movie_features,
        "movie_id_to_row": movie_id_to_row,
        "user_profiles": user_profiles,
        "user_means": user_means,
        "global_mean": global_mean,
    }


def predict_cf(
    model: MatrixFactorizationModel,
    user_id: int,
    movie_ids: list[int] | np.ndarray,
) -> np.ndarray:
    movie_ids = np.asarray(movie_ids)

    predictions = np.full(len(movie_ids), model.global_mean, dtype=float)

    user_known = user_id in model.user_to_idx

    if user_known:
        u = model.user_to_idx[user_id]
        predictions += model.user_bias[u]
    else:
        u = None

    item_indices = np.array(
        [model.item_to_idx.get(int(movie_id), -1) for movie_id in movie_ids]
    )

    known_items = item_indices >= 0

    if np.any(known_items):
        idxs = item_indices[known_items]
        predictions[known_items] += model.item_bias[idxs]

        if user_known:
            predictions[known_items] += model.item_factors[idxs] @ model.user_factors[u]

    return clip_ratings(predictions)


def predict_content(
    content_model: dict,
    user_id: int,
    movie_ids: list[int] | np.ndarray,
) -> np.ndarray:
    movie_ids = np.asarray(movie_ids)

    user_mean = content_model["user_means"].get(
        user_id,
        content_model["global_mean"],
    )

    predictions = np.full(len(movie_ids), user_mean, dtype=float)

    profile = content_model["user_profiles"].get(user_id)

    if profile is None:
        return clip_ratings(predictions)

    row_indices = np.array(
        [
            content_model["movie_id_to_row"].get(int(movie_id), -1)
            for movie_id in movie_ids
        ]
    )

    known_rows = row_indices >= 0

    if np.any(known_rows):
        sims = content_model["movie_features"][row_indices[known_rows]].dot(profile)
        sims = np.asarray(sims).ravel()

        predictions[known_rows] = user_mean + 1.5 * sims

    return clip_ratings(predictions)


def predict_hybrid(
    cf_model: MatrixFactorizationModel,
    content_model: dict,
    user_id: int,
    movie_ids: list[int] | np.ndarray,
    cf_weight: float = 0.65,
) -> np.ndarray:
    cf_predictions = predict_cf(cf_model, user_id, movie_ids)
    content_predictions = predict_content(content_model, user_id, movie_ids)

    predictions = (
        cf_weight * cf_predictions
        + (1.0 - cf_weight) * content_predictions
    )

    return clip_ratings(predictions)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    error = y_true - y_pred

    rmse = float(np.sqrt(np.mean(error ** 2)))
    mae = float(np.mean(np.abs(error)))

    return {
        "RMSE": rmse,
        "MAE": mae,
    }


def evaluate_rating_prediction(
    test: pd.DataFrame,
    cf_model: MatrixFactorizationModel,
    content_model: dict,
    cf_weight: float,
) -> pd.DataFrame:
    y_true = test["rating"].to_numpy(dtype=float)

    predictions = {
        "Content-based": [],
        "Collaborative filtering": [],
        "Hybrid": [],
    }

    for row in test.itertuples(index=False):
        user_id = int(row.userId)
        movie_id = int(row.movieId)

        predictions["Content-based"].append(
            predict_content(content_model, user_id, [movie_id])[0]
        )

        predictions["Collaborative filtering"].append(
            predict_cf(cf_model, user_id, [movie_id])[0]
        )

        predictions["Hybrid"].append(
            predict_hybrid(
                cf_model,
                content_model,
                user_id,
                [movie_id],
                cf_weight,
            )[0]
        )

    rows = []

    for model_name, pred_list in predictions.items():
        metrics = regression_metrics(y_true, np.asarray(pred_list))
        rows.append({"model": model_name, **metrics})

    return pd.DataFrame(rows)


def ranking_metrics_at_k(
    train: pd.DataFrame,
    test: pd.DataFrame,
    movies: pd.DataFrame,
    cf_model: MatrixFactorizationModel,
    content_model: dict,
    model_name: str,
    k: int = 10,
    relevant_threshold: float = 4.0,
    cf_weight: float = 0.65,
) -> dict:
    all_movie_ids = movies["movieId"].to_numpy()

    train_items_by_user = (
        train.groupby("userId")["movieId"]
        .apply(set)
        .to_dict()
    )

    test_relevant_by_user = (
        test[test["rating"] >= relevant_threshold]
        .groupby("userId")["movieId"]
        .apply(set)
        .to_dict()
    )

    precision_values = []
    recall_values = []
    f1_values = []

    for user_id, relevant_items in test_relevant_by_user.items():
        watched_items = train_items_by_user.get(user_id, set())

        candidate_movie_ids = np.array(
            [movie_id for movie_id in all_movie_ids if movie_id not in watched_items]
        )

        if len(candidate_movie_ids) == 0 or len(relevant_items) == 0:
            continue

        if model_name == "Content-based":
            scores = predict_content(content_model, int(user_id), candidate_movie_ids)

        elif model_name == "Collaborative filtering":
            scores = predict_cf(cf_model, int(user_id), candidate_movie_ids)

        elif model_name == "Hybrid":
            scores = predict_hybrid(
                cf_model,
                content_model,
                int(user_id),
                candidate_movie_ids,
                cf_weight,
            )

        else:
            raise ValueError(f"Unknown model name: {model_name}")

        top_count = min(k, len(candidate_movie_ids))

        top_positions = np.argpartition(scores, -top_count)[-top_count:]
        top_positions = top_positions[np.argsort(scores[top_positions])[::-1]]

        recommended_items = set(candidate_movie_ids[top_positions])

        hits = len(recommended_items.intersection(relevant_items))

        precision = hits / top_count
        recall = hits / len(relevant_items)

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    return {
        "model": model_name,
        f"Precision@{k}": float(np.mean(precision_values)),
        f"Recall@{k}": float(np.mean(recall_values)),
        f"F1@{k}": float(np.mean(f1_values)),
        "evaluated_users": len(precision_values),
    }


def recommend_for_user(
    user_id: int,
    train: pd.DataFrame,
    movies: pd.DataFrame,
    cf_model: MatrixFactorizationModel,
    content_model: dict,
    top_n: int = 10,
    cf_weight: float = 0.65,
) -> pd.DataFrame:
    watched_items = set(
        train.loc[train["userId"] == user_id, "movieId"].to_numpy()
    )

    candidate_movies = movies.loc[~movies["movieId"].isin(watched_items)].copy()
    candidate_ids = candidate_movies["movieId"].to_numpy()

    candidate_movies["content_score"] = predict_content(
        content_model,
        user_id,
        candidate_ids,
    )

    candidate_movies["collaborative_score"] = predict_cf(
        cf_model,
        user_id,
        candidate_ids,
    )

    candidate_movies["hybrid_score"] = predict_hybrid(
        cf_model,
        content_model,
        user_id,
        candidate_ids,
        cf_weight,
    )

    columns = [
        "movieId",
        "title",
        "genres",
        "content_score",
        "collaborative_score",
        "hybrid_score",
    ]

    return (
        candidate_movies
        .sort_values("hybrid_score", ascending=False)
        .head(top_n)[columns]
    )


def save_artifacts(path: Path, artifacts: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("wb") as file:
        pickle.dump(artifacts, file)


def load_artifacts(path: Path) -> dict:
    with path.open("rb") as file:
        return pickle.load(file)
