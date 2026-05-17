# Part II — Hybrid Movie Recommendation System

University project — **Topic 2.2: Implementation of a Recommendation System**
(Course: *Data Warehouses and Business Intelligence*).

A hybrid movie recommender on the **MovieLens latest-small** dataset
(~100k ratings, 610 users, 9,742 movies) combining a content-based model
with a collaborative-filtering model and serving the results through a
Streamlit web app. The repo also ships scripts that auto-generate the
required Word report and PowerPoint deck from the live evaluation
results.

---

## 1. What is implemented

| Component | Where | Purpose |
|---|---|---|
| **Content-based model** | [src/recommender_core.py](src/recommender_core.py) (`fit_content_model`, `predict_content`) | TF-IDF over movie genres + per-user genre profile from movies rated >= 4.0 |
| **Collaborative filtering model** | [src/recommender_core.py](src/recommender_core.py) (`train_matrix_factorization`, `predict_cf`) | Matrix factorization with biases, trained by SGD (24 factors, 25 epochs) |
| **Hybrid model** | [src/recommender_core.py](src/recommender_core.py) (`predict_hybrid`) | Weighted combination: `0.65 * CF + 0.35 * content` |
| **Rating-prediction evaluation** | [src/recommender_core.py](src/recommender_core.py) (`evaluate_rating_prediction`) | RMSE and MAE on a held-out test set (20% per user) |
| **Top-K ranking evaluation** | [src/recommender_core.py](src/recommender_core.py) (`ranking_metrics_at_k`) | Precision@10, Recall@10, F1@10 (relevance threshold = 4.0) |
| **Recommendation generation** | [src/recommender_core.py](src/recommender_core.py) (`recommend_for_user`) | Top-N for any user, excluding movies already rated |
| **Data download** | [src/01_download_data.py](src/01_download_data.py) | Downloads + unzips MovieLens latest-small |
| **Training & evaluation pipeline** | [src/02_train_evaluate.py](src/02_train_evaluate.py) | End-to-end: load, clean, split, train, evaluate, save artifacts, render figures |
| **Web app** | [src/03_app.py](src/03_app.py) | Streamlit UI: pick a user, show their rated movies and the top-N recommendations |
| **Report generator** | [tools/generate_report.py](tools/generate_report.py) | Builds [report/Part_II_Report.docx](report/Part_II_Report.docx) from the live CSVs and PNGs |
| **Presentation generator** | [tools/generate_presentation.py](tools/generate_presentation.py) | Builds [presentation/Part_II_Presentation.pptx](presentation/Part_II_Presentation.pptx) |

---

## 2. Project structure

```text
business-intelligence-part-2/
├── data/
│   ├── raw/ml-latest-small/    (downloaded by 01_download_data.py)
│   │   ├── ratings.csv         (~100k rows)
│   │   ├── movies.csv          (9,742 rows)
│   │   ├── tags.csv
│   │   └── links.csv
│   └── processed/              (produced by 02_train_evaluate.py)
│       ├── ratings_train.csv
│       ├── ratings_test.csv
│       └── movies_clean.csv
│
├── outputs/                    (produced by 02_train_evaluate.py)
│   ├── tables/
│   │   ├── dataset_summary.csv
│   │   ├── rating_prediction_metrics.csv
│   │   ├── ranking_metrics_at_10.csv
│   │   ├── recommendations_user_1.csv
│   │   ├── recommendations_user_325.csv
│   │   └── recommendations_user_610.csv
│   ├── figures/
│   │   ├── rating_distribution.png
│   │   ├── rmse_mae_comparison.png
│   │   └── ranking_metrics_at_10.png
│   └── model/
│       └── recommender_artifacts.pkl   (~10 MB — pickled trained models + data)
│
├── src/
│   ├── 01_download_data.py     (downloader)
│   ├── 02_train_evaluate.py    (training + evaluation pipeline)
│   ├── 03_app.py               (Streamlit web app)
│   └── recommender_core.py     (models, evaluation, recommendation logic)
│
├── tools/
│   ├── generate_report.py      (writes report/Part_II_Report.docx)
│   └── generate_presentation.py(writes presentation/Part_II_Presentation.pptx)
│
├── report/Part_II_Report.docx
├── presentation/Part_II_Presentation.pptx
├── requirements.txt
└── README.md  (this file)
```

---

## 3. Quick start (TL;DR)

```bash
# 1. Set up an isolated Python environment
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Download the MovieLens dataset (~1 MB zip)
python src/01_download_data.py

# 3. Train and evaluate (~1–2 minutes)
python src/02_train_evaluate.py

# 4. Launch the web app
streamlit run src/03_app.py
```

`tools/generate_report.py` and `tools/generate_presentation.py` are
optional and require `python-docx` / `python-pptx` (see step 7).

---

## 4. Prerequisites

- **Python 3.11.x** (the pinned package versions in `requirements.txt` are tested against this).
- **macOS / Linux / Windows** with a working terminal.
- About **500 MB free disk** for the venv + dataset + outputs.
- Internet access on first run (only `01_download_data.py` needs the network).

`requirements.txt`:

```txt
numpy==2.1.3
pandas==2.2.3
scikit-learn==1.5.2
matplotlib==3.9.2
streamlit==1.40.2
```

---

## 5. End-to-end pipeline (step by step)

Every script is idempotent — you can re-run any step without breaking the
others. All paths in scripts are resolved relative to the repo root, so
you can run them from any working directory.

### 5.1 Download the data — `src/01_download_data.py`

```bash
python src/01_download_data.py
```

**What it does:** downloads `ml-latest-small.zip` from
`files.grouplens.org` into `data/raw/`, then unzips it into
`data/raw/ml-latest-small/`. Skips the download/unzip if the files
already exist.

**Verify:**

```bash
ls data/raw/ml-latest-small
# Expected: README.txt  links.csv  movies.csv  ratings.csv  tags.csv
```

### 5.2 Train and evaluate — `src/02_train_evaluate.py`

```bash
python src/02_train_evaluate.py
```

**What it does (in order):**

1. Loads `ratings.csv` and `movies.csv`.
2. Cleans:
   - drops rows with missing `userId` / `movieId` / `rating`;
   - casts `userId`, `movieId` to `int`, `rating` to `float`;
   - drops ratings outside `[0.5, 5.0]`;
   - de-duplicates `(userId, movieId)` pairs (keeps the last);
   - drops movies missing `title` or `genres`;
   - drops ratings for movies absent from `movies.csv`.
3. Splits per user into 80/20 train/test (`random_state=42`,
   `min_test_items=1`).
4. Trains the **collaborative filtering** model
   (`train_matrix_factorization` — 24 factors, 25 SGD epochs,
   `lr=0.01`, `reg=0.04`).
5. Trains the **content-based** model (`fit_content_model` —
   TF-IDF over genres, per-user weighted-average profile of
   movies rated >= 4.0).
6. Evaluates all three models on the test set
   (RMSE, MAE, Precision/Recall/F1@10).
7. Generates top-10 recommendations for three representative users
   (smallest `userId`, median `userId`, largest `userId`).
8. Saves tables (CSV), figures (PNG), and a pickled artifact bundle.

**Expected runtime:** ~1–2 minutes on a modern laptop. The CF training
loop is the bottleneck (~25 epochs over ~80k ratings).

**Expected stdout:**

```
Training collaborative filtering model...
Training content-based model...
Evaluating rating prediction...
Evaluating top-K recommendation quality...

Finished.
Tables saved in: .../outputs/tables
Figures saved in: .../outputs/figures
Model saved in: .../outputs/model/recommender_artifacts.pkl

Rating prediction metrics:
                     model      RMSE       MAE
0            Content-based  1.168661  0.900561
1  Collaborative filtering  0.864630  0.665702
2                   Hybrid  0.894149  0.675349

Ranking metrics at K=10:
                     model  Precision@10  Recall@10     F1@10  evaluated_users
0            Content-based      0.006010   0.005283  0.004859              599
1  Collaborative filtering      0.030384   0.022410  0.019776              599
2                   Hybrid      0.039399   0.027476  0.025254              599
```

**Verify:**

```bash
ls outputs/tables outputs/figures outputs/model
# tables:  dataset_summary.csv  ranking_metrics_at_10.csv  rating_prediction_metrics.csv
#          recommendations_user_1.csv  recommendations_user_325.csv  recommendations_user_610.csv
# figures: ranking_metrics_at_10.png  rating_distribution.png  rmse_mae_comparison.png
# model:   recommender_artifacts.pkl
```

### 5.3 Run the web app — `src/03_app.py`

```bash
streamlit run src/03_app.py
```

Streamlit opens `http://localhost:8501` in your browser. The app:

1. Loads the pickled artifacts (cached across reruns).
2. Lets you pick any of the 610 user IDs from a dropdown.
3. Shows the 20 highest-rated movies for that user (training-set view).
4. Computes and shows the top-N recommendations on the fly,
   with the content/CF/hybrid scores side-by-side.
5. Adjustable top-N slider (5–20, default 10).

If the artifact file is missing the app prints a friendly error telling
you to run step 5.2 first.

**Verify without a browser** (uses Streamlit's testing harness):

```bash
cd src && python -c "
from streamlit.testing.v1 import AppTest
at = AppTest.from_file('03_app.py', default_timeout=60).run()
assert at.exception == [], at.exception
print('Title:        ', [e.value for e in at.title])
print('Subheaders:   ', [e.value for e in at.subheader])
print('Users:        ', len(at.selectbox[0].options))
print('Rec rows:     ', len(at.dataframe[1].value))
print('Rec columns:  ', list(at.dataframe[1].value.columns))
"
```

Expected output:

```
Title:         ['Hybrid Movie Recommendation System']
Subheaders:    ['Movies already rated by this user', 'Recommended new movies', 'How to read the scores']
Users:         610
Rec rows:      10
Rec columns:   ['movieId', 'title', 'genres', 'content_score', 'collaborative_score', 'hybrid_score']
```

---

## 6. How the models work (one paragraph each)

**Content-based.** Each movie is represented by a TF-IDF vector over its
genre tokens (e.g. `Action Adventure` → a sparse vector). For each user,
a profile is built as the L2-normalized, rating-weighted sum of the
TF-IDF vectors of movies they rated >= 4.0. A candidate movie's score
is `user_mean_rating + 1.5 * cosine_similarity(profile, movie_vector)`,
clipped to `[0.5, 5.0]`. Users with no liked movies fall back to their
mean rating.

**Collaborative filtering.** Classic biased matrix factorization trained
by stochastic gradient descent. Each user `u` and movie `i` get a bias
plus a 24-dimensional latent factor. The prediction is
`global_mean + b_u + b_i + p_u · q_i`. Loss is squared error plus L2
regularization on biases and factors. Unknown user or unknown movie
falls back gracefully (global mean ± any known bias).

**Hybrid.** `hybrid = 0.65 * cf + 0.35 * content`, then clipped to
`[0.5, 5.0]`. The weight `CF_WEIGHT = 0.65` is set in
[src/02_train_evaluate.py:31](src/02_train_evaluate.py#L31). It
intentionally favors CF because CF has the stronger RMSE on this
dataset, but content adds enough diversity to win on top-K ranking
metrics.

---

## 7. Generating the deliverables (report + deck + zip)

The report and deck are produced **from the live CSVs and PNGs** — so
they always reflect the most recent training run.

These two generators are not in `requirements.txt` (they're tooling, not
runtime deps). Install once:

```bash
pip install python-docx python-pptx
```

Generate the Word report (`report/Part_II_Report.docx`):

```bash
python tools/generate_report.py
```

Generate the PowerPoint deck (`presentation/Part_II_Presentation.pptx`):

```bash
python tools/generate_presentation.py
```

Build the submission zip (`AM1-AM2.zip`, ~5.7 MB, excludes `.venv`,
`.git`, `__pycache__`, the raw dataset zip):

```bash
rm -f AM1-AM2.zip
zip -r AM1-AM2.zip . \
  -x "./.venv/*" -x "./.git/*" -x "./AM1-AM2.zip" \
  -x "./data/raw/ml-latest-small.zip" \
  -x "*/__pycache__/*" -x ".DS_Store" -x "*/.DS_Store"
```

---

## 8. Latest evaluation results

Numbers from the most recent training run on this repo
(`random_state=42`, MovieLens latest-small,
`100,836 ratings / 610 users / 9,742 movies`).

**Rating prediction (lower is better):**

| Model | RMSE | MAE |
|---|---:|---:|
| Content-based | 1.169 | 0.901 |
| Collaborative filtering | **0.865** | **0.666** |
| Hybrid | 0.894 | 0.675 |

**Top-10 ranking quality (higher is better):**

| Model | Precision@10 | Recall@10 | F1@10 |
|---|---:|---:|---:|
| Content-based | 0.006 | 0.005 | 0.005 |
| Collaborative filtering | 0.030 | 0.022 | 0.020 |
| Hybrid | **0.039** | **0.027** | **0.025** |

**Takeaways:**

- **Collaborative filtering wins point-estimate prediction** (RMSE/MAE) —
  expected: it directly optimizes squared error on observed ratings.
- **Hybrid wins top-10 ranking** (Precision/Recall/F1@10) — the
  content-based component pushes genre-relevant candidates into the
  top of the list, which is what ranking metrics reward.
- **Content-based alone is the weakest model**, both on accuracy and
  ranking — genre alone is a coarse signal on this dataset.

---

## 9. Configuration

Knobs you can change without touching the model code:

| Constant | File | Default | Effect |
|---|---|---:|---|
| `CF_WEIGHT` | [src/02_train_evaluate.py:31](src/02_train_evaluate.py#L31) | `0.65` | Weight of CF in the hybrid (`0.0` = pure content, `1.0` = pure CF) |
| `TOP_K` | [src/02_train_evaluate.py:32](src/02_train_evaluate.py#L32) | `10` | K for Precision@K / Recall@K / F1@K and for `recommend_for_user` |
| `n_factors` | `train_matrix_factorization` arg | `24` | Latent dimensions in CF |
| `n_epochs` | `train_matrix_factorization` arg | `25` | SGD passes over the training data |
| `learning_rate` | `train_matrix_factorization` arg | `0.01` | SGD step size |
| `regularization` | `train_matrix_factorization` arg | `0.04` | L2 penalty on biases and factors |
| `random_state` | `split_train_test_by_user` arg | `42` | Reproducibility of the train/test split and SGD shuffles |
| `test_fraction` | `split_train_test_by_user` arg | `0.2` | Per-user share of ratings held out for evaluation |
| `relevant_threshold` | `ranking_metrics_at_k` arg | `4.0` | Minimum rating considered "relevant" for ranking metrics |

---

## 10. Reproducibility

- All randomness is seeded with `random_state=42` (NumPy `default_rng`
  for the split and SGD shuffles).
- Re-running `02_train_evaluate.py` produces the same metrics
  bit-for-bit on the same Python + numpy versions.
- The pickled artifact bundle in `outputs/model/recommender_artifacts.pkl`
  is enough to reproduce the app and the report without retraining.

---

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `FileNotFoundError: ratings.csv` when running step 5.2 | Run `python src/01_download_data.py` first. |
| `Model file not found` in the Streamlit app | Run `python src/02_train_evaluate.py` first. |
| `ModuleNotFoundError: streamlit` (or any pinned package) | Activate the venv (`source .venv/bin/activate`) and re-run `pip install -r requirements.txt`. |
| Streamlit opens but the page is blank | Hard-refresh the browser, or kill the server (`Ctrl-C`) and re-run. |
| Training is suspiciously fast and metrics look random | You're probably running on a tiny ratings file — verify `wc -l data/raw/ml-latest-small/ratings.csv` is ~100,837. |
| Want to retrain with different hyperparameters | Edit the constants in `src/02_train_evaluate.py` (section 9 above), re-run step 5.2, then optionally re-run the report/deck generators in step 7 to refresh the deliverables. |

---

## 12. Notes before submitting

1. **Rename the zip** from `AM1-AM2.zip` to use your real student
   registration numbers (e.g. `p12345-p67890.zip`) per the assignment
   spec.
2. **Edit the title page of the report.** The current cover page in
   [report/Part_II_Report.docx](report/Part_II_Report.docx) contains the
   placeholder text `AM1 Name Surname, AM2 Name Surname`. Either edit
   the docx directly in Word, or change the strings near the top of
   [tools/generate_report.py](tools/generate_report.py) (look for
   "Students: AM1 …") and re-run `python tools/generate_report.py`.
3. **Edit slide 1 of the presentation.** Same placeholder in
   [presentation/Part_II_Presentation.pptx](presentation/Part_II_Presentation.pptx)
   — edit in PowerPoint, or change the title-slide subtitle in
   [tools/generate_presentation.py](tools/generate_presentation.py)
   (look for `add_title_slide`) and re-run
   `python tools/generate_presentation.py`.
4. Submit the zip through Lefkippos in the Assignments area.
