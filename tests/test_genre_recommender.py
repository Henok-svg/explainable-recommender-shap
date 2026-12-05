import math
import unittest

import pandas as pd

from genre_recommender import (
    GenreProfileRecommender,
    evaluate_top_k,
    per_user_temporal_split,
    rank_unseen_movies,
)


class GenreProfileRecommenderTests(unittest.TestCase):
    def setUp(self):
        self.ratings = pd.DataFrame(
            [
                ("u1", "m1", 5.0),
                ("u1", "m2", 1.0),
                ("u2", "m1", 4.0),
            ],
            columns=["user", "item", "rating"],
        )
        self.features = pd.DataFrame(
            [
                ("m1", 1, 0),
                ("m2", 0, 1),
                ("m3", 1, 0),
                ("m4", 0, 0),
            ],
            columns=["movie_id", "Drama", "Comedy"],
        )
        self.model = GenreProfileRecommender(
            ["Drama", "Comedy"], shrinkage=0
        ).fit(self.ratings, self.features)

    def test_learns_genre_preferences_relative_to_user_average(self):
        self.assertGreater(self.model.predict("u1", "m3"), self.model.user_means["u1"])
        self.assertLess(self.model.predict("u1", "m2"), self.model.user_means["u1"])

    def test_explanation_contributions_reconstruct_score(self):
        explanation = self.model.explain("u1", "m3")
        self.assertAlmostEqual(
            explanation["score"],
            explanation["user_baseline"]
            + explanation["item_prior"]
            + sum(explanation["genre_contributions"].values()),
        )

    def test_sparse_movie_average_is_shrunk_toward_global_mean(self):
        raw_difference = 1.0 - self.model.global_mean
        self.assertLess(abs(self.model.movie_priors["m2"]), abs(raw_difference))

    def test_unknown_user_falls_back_to_global_average(self):
        explanation = self.model.explain("new-user", "m1")
        self.assertEqual(explanation["user_baseline"], self.model.global_mean)

    def test_ranking_only_includes_unseen_movies_and_is_deterministic(self):
        ranked = rank_unseen_movies(
            "u1",
            {"m1"},
            ["m3", "m2", "m4"],
            lambda _user, item: {"m3": 2.0, "m2": 2.0, "m4": 1.0}[item],
            k=2,
        )
        self.assertEqual(ranked, ["m2", "m3"])

    def test_top_k_metrics_match_binary_relevance(self):
        metrics = evaluate_top_k(
            {"u1": {"a", "b"}, "u2": {"c"}},
            {"u1": ["a", "x"], "u2": ["c", "b"]},
            catalog_size=4,
            k=2,
        )
        self.assertAlmostEqual(metrics["Recall@2"], 0.75)
        expected_ndcg = (1 / (1 + 1 / math.log2(3)) + 1) / 2
        self.assertAlmostEqual(metrics["NDCG@2"], expected_ndcg)
        self.assertAlmostEqual(metrics["Catalog coverage@2"], 1.0)

    def test_temporal_split_keeps_each_users_timestamp_order(self):
        interactions = pd.DataFrame(
            [
                ("u1", "m1", 1),
                ("u1", "m2", 2),
                ("u1", "m3", 2),
                ("u1", "m4", 3),
                ("u2", "m1", 5),
                ("u2", "m2", 6),
            ],
            columns=["user", "item", "timestamp"],
        )
        train, test = per_user_temporal_split(interactions, train_fraction=0.5)

        self.assertEqual(set(test.loc[test["user"] == "u1", "timestamp"]), {2, 3})
        for user in interactions["user"].unique():
            user_train = train.loc[train["user"] == user, "timestamp"]
            user_test = test.loc[test["user"] == user, "timestamp"]
            self.assertLess(user_train.max(), user_test.min())

    def test_temporal_split_rejects_users_without_two_timestamps(self):
        interactions = pd.DataFrame(
            [("u1", "m1", 1)],
            columns=["user", "item", "timestamp"],
        )
        with self.assertRaisesRegex(ValueError, "at least two ratings"):
            per_user_temporal_split(interactions)


if __name__ == "__main__":
    unittest.main()
