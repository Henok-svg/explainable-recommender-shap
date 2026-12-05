# Explainable Movie Recommendations: SVD, Genres & SHAP

**Author:** Henok Sisay Admasu  
**Tools:** Python · Surprise · SHAP · Pandas · NumPy · Matplotlib

## Project overview

This project compares three approaches using the **MovieLens 100K** ratings dataset:

1. **Surprise SVD:** collaborative filtering that learns latent user and movie factors from ratings.
2. **Genre profile:** an intentionally transparent model that scores movies from a user's training-set genre preferences and a smoothed movie-rating prior.
3. **Most-rated popularity:** recommends the movies with the most training-set ratings; its rating-prediction baseline is the training-set global mean.

The notebook also uses KernelSHAP to inspect five held-out SVD predictions. SHAP is an explainer for the SVD model; it is separate from the genre-profile recommender.

## Genre-profile model

For each user, the model estimates how their ratings for each genre differ from their own average rating. Sparse genre estimates are shrunk toward zero. It then scores a movie using:

```text
user's training-set average
+ shrunk movie-rating prior
+ average contribution of the movie's genres for that user
```

The movie prior is computed from training ratings and shrunk toward the training-set global mean. Because this is a ranking score, it can exceed the dataset's 1–5 rating range; it is clipped only when calculating rating RMSE.

Example explanation: for one sample recommendation, the notebook reports an item prior and genre contributions such as `Item prior +0.85; Drama +0.05`. These are components of the model's ranking score, not causal claims about a viewer's tastes.

## Evaluation

All three approaches are evaluated on the same three seeded 80/20 random holdout splits (seeds 42, 43, and 44). For ranking, the notebook considers movies not rated by that user in training and treats held-out ratings of 4 or 5 as relevant. It reports rating RMSE, macro Recall@10 and NDCG@10 across users with at least one relevant held-out rating, plus catalog coverage. The results below are mean ± standard deviation across the three splits.

| Model | Rating RMSE ↓ | Recall@10 ↑ | NDCG@10 ↑ | Catalog coverage@10 ↑ |
|---|---:|---:|---:|---:|
| SVD collaborative filtering | 0.9374 ± 0.0040 | 0.0505 ± 0.0024 | 0.0833 ± 0.0030 | 0.1468 ± 0.0036 |
| Genre profile | 0.9504 ± 0.0026 | 0.0602 ± 0.0013 | 0.0934 ± 0.0005 | 0.0569 ± 0.0028 |
| Most-rated popularity | 1.1282 ± 0.0059 | 0.1382 ± 0.0048 | 0.1727 ± 0.0047 | 0.0317 ± 0.0009 |

SVD gives the strongest rating predictions. The popularity baseline has the highest offline ranking metrics, but recommends from only about 3% of the catalog; this concentration means its high Recall/NDCG should not be mistaken for personalized or diverse recommendations. The genre model provides more direct explanations, but does not outperform popularity on these ranking metrics. These are three random holdouts, not a time-based evaluation or proof of general superiority.

### Chronological holdout

The notebook also sorts each user's ratings by timestamp, trains on earlier ratings, and tests on later ratings. Ratings with the same timestamp are kept on the same side of the split. This produced 78,595 training ratings and 21,405 later test ratings across 943 users. The relevance threshold and unseen-item candidate rule are the same as above.

| Model | Rating RMSE ↓ | Recall@10 ↑ | NDCG@10 ↑ | Catalog coverage@10 ↑ |
|---|---:|---:|---:|---:|
| SVD collaborative filtering | **0.9912** | 0.0381 | 0.0555 | **0.1546** |
| Genre profile | 1.0288 | 0.0426 | 0.0611 | 0.0678 |
| Most-rated popularity | 1.2060 | **0.0796** | **0.1033** | 0.0434 |

The chronological holdout is harder than the random holdouts for all three models. SVD remains best at rating prediction and catalog coverage; the popularity baseline has the highest top-10 ranking metrics but limited catalog coverage. This is one temporal cutoff, so results can still depend on the chosen period.

## SHAP visualizations

SHAP explains the SVD model's 100 user factors, 100 movie factors, and two biases for five held-out user/movie pairs. Latent dimensions are learned mathematical coordinates, not labels like “likes comedy.” The summary plot covers only those five examples, not the whole dataset.

![SHAP summary for five held-out pairs](assets/shap_summary_plot.png)

![SHAP force plot for user 907 and movie 143](assets/shap_force_plot_user_907_movie_143.png)

## Repository contents

- [explainable_movie_recommender.ipynb](explainable_movie_recommender.ipynb) — downloads MovieLens 100K if needed, evaluates three recommenders using random and chronological splits, prints example explanations, and generates SHAP plots.
- [genre_recommender.py](genre_recommender.py) — transparent genre-profile scoring, unseen-movie ranking, and top-K metrics.
- [tests/test_genre_recommender.py](tests/test_genre_recommender.py) — focused tests for genre scoring, explanations, ranking, and metrics.
- [requirements.txt](requirements.txt) — pinned dependencies for the tested setup.
- [assets/](assets/) — generated SHAP plots.

## Run it locally

Tested with Python 3.14.3. From the repository root in PowerShell:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

Open `explainable_movie_recommender.ipynb` and run the cells from top to bottom. The notebook imports `genre_recommender.py`, so keep both files in the repository root. It downloads the MovieLens files with `curl` if they are missing; `.gitignore` keeps those data files and the virtual environment out of Git.

Run the focused tests with:

```powershell
python -m unittest discover -s tests -v
```
