"""A transparent movie recommender based on users' genre rating history."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import pandas as pd


class GenreProfileRecommender:
    """Score movies from a user's training-set genre rating preferences."""

    def __init__(
        self,
        genre_columns: Sequence[str],
        shrinkage: float = 10.0,
        item_shrinkage: float = 20.0,
    ):
        if not genre_columns:
            raise ValueError("At least one genre column is required.")
        if shrinkage < 0:
            raise ValueError("shrinkage must be non-negative.")
        if item_shrinkage < 0:
            raise ValueError("item_shrinkage must be non-negative.")

        self.genre_columns = tuple(genre_columns)
        self.shrinkage = shrinkage
        self.item_shrinkage = item_shrinkage
        self.global_mean = 0.0
        self.user_means: dict[str, float] = {}
        self.genre_preferences: dict[tuple[str, str], float] = {}
        self.movie_priors: dict[str, float] = {}
        self.movie_genres: dict[str, tuple[str, ...]] = {}

    def fit(self, train_ratings: pd.DataFrame, movie_features: pd.DataFrame):
        """Learn user genre preferences using training ratings only.

        `train_ratings` must contain user, item, and rating columns.
        `movie_features` must contain movie_id and one binary column per genre.
        """
        rating_columns = {"user", "item", "rating"}
        feature_columns = {"movie_id", *self.genre_columns}
        if not rating_columns.issubset(train_ratings.columns):
            raise ValueError(f"train_ratings must contain {sorted(rating_columns)}.")
        if not feature_columns.issubset(movie_features.columns):
            raise ValueError(f"movie_features must contain {sorted(feature_columns)}.")
        if train_ratings.empty:
            raise ValueError("Cannot fit genre profiles without training ratings.")

        ratings = train_ratings.loc[:, ["user", "item", "rating"]].copy()
        ratings["user"] = ratings["user"].astype(str)
        ratings["item"] = ratings["item"].astype(str)
        ratings["rating"] = pd.to_numeric(ratings["rating"], errors="raise")

        features = movie_features.loc[:, ["movie_id", *self.genre_columns]].copy()
        features["movie_id"] = features["movie_id"].astype(str)
        if features["movie_id"].duplicated().any():
            raise ValueError("movie_features must have one row per movie_id.")

        self.global_mean = float(ratings["rating"].mean())
        self.user_means = ratings.groupby("user")["rating"].mean().astype(float).to_dict()
        item_stats = ratings.groupby("item")["rating"].agg(["mean", "count"])
        self.movie_priors = {
            str(item): float(
                (row["mean"] - self.global_mean)
                * row["count"]
                / (row["count"] + self.item_shrinkage)
            )
            for item, row in item_stats.iterrows()
        }

        training = ratings.merge(
            features,
            left_on="item",
            right_on="movie_id",
            how="left",
            validate="many_to_one",
        )
        training["user_mean"] = training["user"].map(self.user_means)
        training["rating_residual"] = training["rating"] - training["user_mean"]
        training[list(self.genre_columns)] = training[list(self.genre_columns)].fillna(0)

        self.genre_preferences = {}
        for genre in self.genre_columns:
            genre_ratings = training.loc[
                training[genre].eq(1), ["user", "rating_residual"]
            ]
            stats = genre_ratings.groupby("user")["rating_residual"].agg(["mean", "count"])
            for user, row in stats.iterrows():
                support = row["count"] / (row["count"] + self.shrinkage)
                self.genre_preferences[(str(user), genre)] = float(row["mean"] * support)

        self.movie_genres = {
            str(row.movie_id): tuple(
                genre for genre in self.genre_columns if row[genre] == 1
            )
            for _, row in features.iterrows()
        }
        return self

    def explain(self, user_id: str | int, item_id: str | int) -> dict:
        """Return the additive score and per-genre contributions."""
        user = str(user_id)
        item = str(item_id)
        baseline = self.user_means.get(user, self.global_mean)
        item_prior = self.movie_priors.get(item, 0.0)
        genres = self.movie_genres.get(item, ())

        if not genres:
            contributions = {}
        else:
            contributions = {
                genre: self.genre_preferences.get((user, genre), 0.0) / len(genres)
                for genre in genres
            }

        return {
            "user_baseline": float(baseline),
            "item_prior": float(item_prior),
            "genre_contributions": contributions,
            "score": float(baseline + item_prior + sum(contributions.values())),
        }

    def predict(self, user_id: str | int, item_id: str | int) -> float:
        """Return the un-clipped rating score for a user/movie pair."""
        return self.explain(user_id, item_id)["score"]


def rank_unseen_movies(
    user_id: str,
    seen_items: set[str],
    catalog_items: Sequence[str],
    score_function: Callable[[str, str], float],
    k: int,
) -> list[str]:
    """Rank unseen catalog items, breaking score ties by item ID."""
    if k <= 0:
        raise ValueError("k must be positive.")

    scored_items = [
        (str(item), float(score_function(user_id, str(item))))
        for item in catalog_items
        if str(item) not in seen_items
    ]
    scored_items.sort(key=lambda pair: (-pair[1], pair[0]))
    return [item for item, _ in scored_items[:k]]


def evaluate_top_k(
    relevant_by_user: dict[str, set[str]],
    recommended_by_user: dict[str, list[str]],
    catalog_size: int,
    k: int,
) -> dict[str, float]:
    """Compute macro Recall@K, binary NDCG@K, and catalog coverage."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if catalog_size <= 0:
        raise ValueError("catalog_size must be positive.")
    if not relevant_by_user:
        raise ValueError("At least one user with relevant test items is required.")

    recalls = []
    ndcgs = []
    recommended_items = set()

    for user, relevant_items in relevant_by_user.items():
        if not relevant_items:
            continue
        top_items = recommended_by_user.get(user, [])[:k]
        recommended_items.update(top_items)
        recalls.append(len(set(top_items) & relevant_items) / len(relevant_items))

        dcg = sum(
            1 / math.log2(rank + 2)
            for rank, item in enumerate(top_items)
            if item in relevant_items
        )
        ideal_hits = min(len(relevant_items), k)
        idcg = sum(1 / math.log2(rank + 2) for rank in range(ideal_hits))
        ndcgs.append(dcg / idcg)

    if not recalls:
        raise ValueError("No users with relevant test items were evaluated.")

    return {
        f"Recall@{k}": sum(recalls) / len(recalls),
        f"NDCG@{k}": sum(ndcgs) / len(ndcgs),
        f"Catalog coverage@{k}": len(recommended_items) / catalog_size,
    }


def per_user_temporal_split(
    ratings: pd.DataFrame,
    train_fraction: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's interactions chronologically without splitting timestamp ties."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    if not {"user", "timestamp"}.issubset(ratings.columns):
        raise ValueError("ratings must contain user and timestamp columns.")
    if ratings.empty or ratings[["user", "timestamp"]].isna().any().any():
        raise ValueError("ratings must contain non-null user and timestamp values.")

    train_parts = []
    test_parts = []
    for user, user_ratings in ratings.groupby("user", sort=False):
        ordered = user_ratings.sort_values("timestamp", kind="mergesort")
        if len(ordered) < 2:
            raise ValueError(f"User {user} needs at least two ratings to split.")

        split_at = min(max(int(len(ordered) * train_fraction), 1), len(ordered) - 1)
        cutoff = ordered.iloc[split_at]["timestamp"]
        user_train = ordered.loc[ordered["timestamp"] < cutoff]
        user_test = ordered.loc[ordered["timestamp"] >= cutoff]
        if user_train.empty or user_test.empty:
            raise ValueError(f"User {user} needs ratings at multiple timestamps.")
        train_parts.append(user_train)
        test_parts.append(user_test)

    return (
        pd.concat(train_parts).reset_index(drop=True),
        pd.concat(test_parts).reset_index(drop=True),
    )
