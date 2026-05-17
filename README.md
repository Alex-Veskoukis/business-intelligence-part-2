# Part II — Hybrid Movie Recommendation System

University project for **Topic 2.2: Implementation of a Recommendation
System** in the course *Data Warehouses and Business Intelligence*.

This repository contains a complete, working **hybrid movie
recommender** built on the **MovieLens latest-small** dataset
(~100,000 ratings, 610 users, 9,742 movies). It implements three
recommendation algorithms — content-based, collaborative filtering, and
a hybrid that combines both — together with an evaluation pipeline and a
small Streamlit web application that demonstrates the recommendations
for real users.

The sections below walk through everything from installing the editor,
through creating a Python environment, running each script, and
understanding what each algorithm actually does. No prior experience
with recommender systems is assumed.

---

## Table of contents

1. [What is implemented](#1-what-is-implemented)
2. [What you need on your computer](#2-what-you-need-on-your-computer)
3. [Getting the code onto your machine](#3-getting-the-code-onto-your-machine)
4. [Setting up Visual Studio Code](#4-setting-up-visual-studio-code)
5. [Creating a Python virtual environment](#5-creating-a-python-virtual-environment)
6. [Installing the project dependencies](#6-installing-the-project-dependencies)
7. [Project layout](#7-project-layout)
8. [Step 1 — Download the dataset](#8-step-1--download-the-dataset)
9. [Step 2 — Train and evaluate the three models](#9-step-2--train-and-evaluate-the-three-models)
10. [Step 3 — Launch the web application](#10-step-3--launch-the-web-application)
11. [How each algorithm works (in detail)](#11-how-each-algorithm-works-in-detail)
12. [How the evaluation metrics work](#12-how-the-evaluation-metrics-work)
13. [Latest results from this repository](#13-latest-results-from-this-repository)
14. [Configuration knobs](#14-configuration-knobs)
15. [Reproducibility](#15-reproducibility)
16. [Troubleshooting](#16-troubleshooting)
17. [Before submission](#17-before-submission)

---

## 1. What is implemented

| Component | Where it lives | What it does |
|---|---|---|
| Content-based model | [src/recommender_core.py](src/recommender_core.py) (`fit_content_model`, `predict_content`) | Turns each movie's genres into a TF-IDF vector; builds a per-user "taste profile" from highly rated movies; scores candidates by genre similarity |
| Collaborative filtering model | [src/recommender_core.py](src/recommender_core.py) (`train_matrix_factorization`, `predict_cf`) | Matrix factorization with biases, trained by stochastic gradient descent (24 latent factors, 25 epochs) |
| Hybrid model | [src/recommender_core.py](src/recommender_core.py) (`predict_hybrid`) | Weighted combination of the other two: `0.65 × CF + 0.35 × content` |
| Rating-prediction evaluation | [src/recommender_core.py](src/recommender_core.py) (`evaluate_rating_prediction`) | Computes RMSE and MAE on a held-out 20% test set |
| Top-K ranking evaluation | [src/recommender_core.py](src/recommender_core.py) (`ranking_metrics_at_k`) | Computes Precision@10, Recall@10, F1@10 |
| Per-user recommendation | [src/recommender_core.py](src/recommender_core.py) (`recommend_for_user`) | Produces the top-N hybrid recommendations for any user |
| Data downloader | [src/01_download_data.py](src/01_download_data.py) | Fetches and unpacks the MovieLens archive |
| Training & evaluation script | [src/02_train_evaluate.py](src/02_train_evaluate.py) | The end-to-end pipeline: load, clean, split, train, evaluate, draw figures, save artifacts |
| Streamlit web app | [src/03_app.py](src/03_app.py) | Pick a user, see their ratings, see their personalized top-N recommendations |

---

## 2. What you need on your computer

**Required software:**

- **Python 3.11.x** (the pinned library versions in `requirements.txt`
  are tested against this version). Download from
  <https://www.python.org/downloads/>.
  - On Windows, during installation tick the box that says
    *"Add python.exe to PATH"*.
  - On macOS, after install confirm with `python3.11 --version` in
    Terminal.
- **Visual Studio Code** (a free code editor from Microsoft). Download
  from <https://code.visualstudio.com/>.
- **Git** (only needed if you intend to clone the repository). Comes
  preinstalled on macOS and most Linux distributions. On Windows
  install from <https://git-scm.com/>.

**Hardware:** any modern laptop. The project needs roughly **500 MB**
of free disk space (most of it goes to the Python virtual environment)
and internet access **once**, for the initial dataset download.

---

## 3. Getting the code onto your machine

**Option A — Clone with git** (recommended if you have git):

```bash
git clone https://github.com/Alex-Veskoukis/business-intelligence-part-2.git
cd business-intelligence-part-2
```

**Option B — Download a zip from GitHub:**

1. Open <https://github.com/Alex-Veskoukis/business-intelligence-part-2>
   in a browser.
2. Click the green **Code** button → **Download ZIP**.
3. Unzip the archive somewhere convenient (for example, your `Documents`
   folder).
4. The unzipped folder will be named
   `business-intelligence-part-2-main` — that is the project folder.

---

## 4. Setting up Visual Studio Code

### 4.1 Install the Python extension

1. Open VS Code.
2. Click the **Extensions** icon in the left sidebar (four squares).
3. In the search box at the top of the Extensions panel, type
   `Python`.
4. Install the extension whose publisher is **Microsoft**. (Several
   third-party Python extensions exist; the official one is the one
   you want.)

### 4.2 Open the project folder

1. From the menu choose **File → Open Folder…**
2. Navigate to the `business-intelligence-part-2` folder from Section 3.
3. Click **Open**.

The Explorer panel on the left should now show folders named `data`,
`outputs`, `src`, plus files like `README.md` and `requirements.txt`.

### 4.3 Open the integrated terminal

From the menu choose **Terminal → New Terminal**. A terminal pane
appears at the bottom of the VS Code window. **Every command in the
sections below goes into this terminal.**

The terminal's prompt should show that you are inside the project
folder (the last segment of the path will be
`business-intelligence-part-2`). If it isn't, run:

```bash
cd /full/path/to/business-intelligence-part-2
```

with the actual path on your machine.

---

## 5. Creating a Python virtual environment

A **virtual environment** (often shortened to *venv*) is a private
sandbox inside the project folder that holds its own copy of Python and
its own libraries. It keeps the project's dependencies separate from
everything else on your computer, so installing or upgrading packages
here will not affect any other Python program you might use.

### 5.1 Create and activate the venv

**macOS / Linux** (in the VS Code terminal):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell refuses to run the activation script and shows a security
error, run this command once and try the activation step again:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 5.2 Confirm the venv is active

After activation, the terminal prompt should start with `(.venv)`. To
double-check, ask the operating system which `python` you are using:

```bash
# macOS / Linux
which python

# Windows
where python
```

The path printed must end inside the `.venv` folder of the project. If
it points anywhere else, the venv is not active — repeat Section 5.1.

### 5.3 Tell VS Code to use this venv

So that VS Code recognises the venv as the Python interpreter for this
project:

1. Press `Cmd+Shift+P` on macOS, or `Ctrl+Shift+P` on Windows / Linux.
2. Type `Python: Select Interpreter` and press Enter.
3. From the list, pick the entry that says something like
   `Python 3.11.x ('.venv': venv) ./.venv/bin/python` (the exact
   wording varies slightly by platform).

After this, any Python file you run from inside VS Code will use the
venv automatically.

---

## 6. Installing the project dependencies

With the venv active, install all the libraries the project needs in a
single command:

```bash
pip install -r requirements.txt
```

This takes ~30–60 seconds. It installs:

| Library | Why it is needed |
|---|---|
| `numpy` | Fast numerical arrays — used in every training and prediction routine |
| `pandas` | Reading the CSV files and manipulating tables of ratings/movies |
| `scikit-learn` | Provides `TfidfVectorizer`, used by the content-based model |
| `matplotlib` | Draws the bar charts saved into `outputs/figures/` |
| `streamlit` | Powers the small web app in Section 10 |

Verify the install succeeded:

```bash
python -c "import numpy, pandas, sklearn, matplotlib, streamlit; print('OK')"
```

Expected output: a single line saying `OK`. A `ModuleNotFoundError`
means either the venv is not active or the previous `pip install` did
not finish — fix whichever and retry.

---

## 7. Project layout

```text
business-intelligence-part-2/
├── data/
│   ├── raw/                       raw MovieLens data (downloaded in Section 8)
│   │   └── ml-latest-small/
│   │       ├── ratings.csv        ~100,000 rows: userId, movieId, rating, timestamp
│   │       ├── movies.csv         9,742 rows: movieId, title, genres
│   │       ├── tags.csv           user-supplied free-text tags (unused)
│   │       └── links.csv          IMDb/TMDb cross-references (unused)
│   └── processed/                 cleaned train/test/movies CSVs (created in Section 9)
│       ├── ratings_train.csv
│       ├── ratings_test.csv
│       └── movies_clean.csv
│
├── outputs/                       everything produced by the evaluation pipeline
│   ├── figures/                   PNG charts
│   ├── tables/                    CSV tables (metrics and per-user recommendations)
│   └── model/                     pickled trained models, used by the web app
│
├── src/
│   ├── 01_download_data.py        downloads + extracts the MovieLens archive
│   ├── 02_train_evaluate.py       trains, evaluates, saves all results
│   ├── 03_app.py                  Streamlit web application
│   └── recommender_core.py        all model code (TF-IDF, matrix factorization, hybrid)
│
├── requirements.txt               pinned library versions
└── README.md                      this file
```

---

## 8. Step 1 — Download the dataset

In the VS Code terminal:

```bash
python src/01_download_data.py
```

**What this does, in plain language:**

- Downloads a small zip archive (`ml-latest-small.zip`, about 1 MB)
  from the official MovieLens server at `files.grouplens.org`.
- Extracts the archive into `data/raw/ml-latest-small/`.
- Prints a list of the files it found so you can see the download
  worked.

The archive contains four CSV files:

| File | Contents |
|---|---|
| `ratings.csv` | Every rating ever given. Columns: `userId`, `movieId`, `rating`, `timestamp`. |
| `movies.csv` | One row per movie. Columns: `movieId`, `title`, `genres` (genres are pipe-separated). |
| `tags.csv` | Free-text tags users wrote on movies. Not used by this project. |
| `links.csv` | IDs to cross-reference IMDb / TMDb. Not used by this project. |

**Expected console output:**

```
Downloading MovieLens latest-small dataset...
Found: .../data/raw/ml-latest-small/ratings.csv
Found: .../data/raw/ml-latest-small/movies.csv
Found: .../data/raw/ml-latest-small/tags.csv
Found: .../data/raw/ml-latest-small/links.csv
Dataset is ready.
```

If you run the script a second time it will say *"Zip file already
exists. Skipping download."* — that is the intended behaviour.

**Verify by listing the folder:**

```bash
ls data/raw/ml-latest-small
```

You should see `README.txt`, `links.csv`, `movies.csv`, `ratings.csv`,
and `tags.csv`.

---

## 9. Step 2 — Train and evaluate the three models

```bash
python src/02_train_evaluate.py
```

This is the heart of the project. It takes roughly **one to two
minutes** on a typical laptop. Below is exactly what happens, in the
order it happens.

### 9.1 Loading and cleaning the data

The script reads `ratings.csv` and `movies.csv` from `data/raw/`, then
applies eight cleaning rules:

1. Drop any row missing `userId`, `movieId`, or `rating`.
2. Cast `userId` and `movieId` to integers, and `rating` to a decimal.
3. Drop ratings outside the valid range 0.5 – 5.0.
4. De-duplicate `(userId, movieId)` pairs, keeping the most recent
   rating.
5. Drop movies with no `title` or no `genres`.
6. Drop ratings whose `movieId` does not appear in `movies.csv`.
7. (For the content model) clean genre strings (replace `|` with a
   space, treat `(no genres listed)` as empty).
8. Fill any missing movie titles with the placeholder
   `Unknown title` so downstream code never crashes on a `NaN`.

After cleaning, the dataset shape is roughly **100,836 ratings · 610
users · 9,742 movies**.

A summary of these numbers is saved to
[outputs/tables/dataset_summary.csv](outputs/tables/dataset_summary.csv).

### 9.2 Splitting into a training set and a test set

For **every individual user**, the script holds out a random 20% of
their ratings as a *test set* and uses the remaining 80% as a
*training set*. The split uses a fixed random seed (`42`), so the same
split is produced every time the script is run.

This per-user split matters: it guarantees that the test set contains
ratings from every user who has enough data, which is what allows the
ranking metrics to be computed for every user.

The resulting CSVs are saved to:

- `data/processed/ratings_train.csv`
- `data/processed/ratings_test.csv`
- `data/processed/movies_clean.csv`

### 9.3 Training the **collaborative filtering** model

The collaborative-filtering model is a **biased matrix factorization**
trained by **stochastic gradient descent**. In one line:

```
predicted_rating  =  global_mean  +  user_bias  +  movie_bias  +  user_vector · movie_vector
```

In plain language:

- Every user gets a small fingerprint of 24 numbers (the
  `user_vector`).
- Every movie gets a small fingerprint of 24 numbers (the
  `movie_vector`).
- The dot product of those two fingerprints captures *how much this
  user's taste lines up with this movie's character*. Add some bias
  terms (the average rating, plus per-user and per-movie offsets) and
  you get a predicted rating.

Those 24 numbers per user and per movie are not designed by hand —
they are *learned* by:

1. Initialising all fingerprints randomly.
2. Looping over every `(user, movie, rating)` triple in the training
   set, 25 times (`n_epochs = 25`).
3. For each triple, computing the current prediction, comparing it to
   the real rating, and **nudging** all the relevant numbers by a
   small amount (controlled by `learning_rate = 0.01`) in the
   direction that reduces the error. The nudges also include a small
   pull-back-toward-zero penalty (`regularization = 0.04`) to prevent
   overfitting.

By the end of the 25 epochs the fingerprints have settled into values
that predict held-out ratings reasonably well.

### 9.4 Training the **content-based** model

The content-based model uses **only** the genres of each movie — no
information from other users at all.

1. Each movie's genre string (for example `Action|Adventure|Sci-Fi`) is
   turned into a numerical vector by **TF-IDF**, a standard
   text-vectorization technique that emphasises rare genres
   (like *Film-Noir*) over common ones (like *Drama*).
2. For each user, the script builds a single **taste profile vector**:
   take the genre vectors of all the movies that user rated
   **4.0 or higher**, multiply each by its rating, sum them, and
   normalise.
3. To score a candidate movie for that user, the script measures the
   **cosine similarity** between the user's profile vector and the
   movie's vector. Similarity of 1.0 means the movie's genres line up
   perfectly with the user's taste; 0.0 means no overlap at all.

The final score formula is:

```
content_score  =  user_mean_rating  +  1.5 × cosine_similarity
```

(clipped to stay between 0.5 and 5.0).

Users who have never rated anything 4.0 or higher fall back to a
slightly smaller pool (their five highest-rated movies). Users with no
ratings at all simply fall back to their average rating.

### 9.5 Building the **hybrid** model

The hybrid model is the **weighted average** of the other two:

```
hybrid_score  =  0.65 × cf_score  +  0.35 × content_score
```

The weight 0.65 was chosen because collaborative filtering is the more
accurate of the two on this dataset, but adding the content signal
noticeably improves the **ranking** results (Section 9.6 explains why).

### 9.6 Evaluating all three models

The script evaluates each of the three models in **two complementary
ways**:

**A. Rating prediction accuracy** — *how close are the predicted
ratings to the real ones?*

- **RMSE** — square root of the average squared error.
- **MAE** — average absolute error.
- For both, **lower is better**.

These are computed on the 20% test set held out in Section 9.2.

**B. Top-10 ranking quality** — *if we recommend 10 movies, how many
are actually good?*

- A test movie is considered **relevant** for a user if their actual
  test-set rating was 4.0 or higher.
- For each user, the model ranks all movies that user has *not* seen
  in the training set, the top 10 are kept, and how many of those 10
  are in the user's relevant test set is counted.
- From that count three numbers are computed:
  - **Precision@10** = (relevant in top 10) ÷ 10
  - **Recall@10** = (relevant in top 10) ÷ (total relevant test items
    for the user)
  - **F1@10** = harmonic mean of the two
- For all three, **higher is better**.

### 9.7 Outputs you should have after the script finishes

| File | What is inside |
|---|---|
| [outputs/tables/dataset_summary.csv](outputs/tables/dataset_summary.csv) | Number of ratings, users, movies; rating min/max/mean |
| [outputs/tables/rating_prediction_metrics.csv](outputs/tables/rating_prediction_metrics.csv) | RMSE and MAE for each of the three models |
| [outputs/tables/ranking_metrics_at_10.csv](outputs/tables/ranking_metrics_at_10.csv) | Precision@10, Recall@10, F1@10 for each model |
| `outputs/tables/recommendations_user_1.csv` | Top-10 hybrid recommendations for the user with the smallest userId |
| `outputs/tables/recommendations_user_325.csv` | Top-10 for a representative middle-user |
| `outputs/tables/recommendations_user_610.csv` | Top-10 for the user with the largest userId |
| [outputs/figures/rating_distribution.png](outputs/figures/rating_distribution.png) | Bar chart: how often each rating value appears |
| [outputs/figures/rmse_mae_comparison.png](outputs/figures/rmse_mae_comparison.png) | Bar chart: RMSE and MAE per model |
| [outputs/figures/ranking_metrics_at_10.png](outputs/figures/ranking_metrics_at_10.png) | Bar chart: top-10 metrics per model |
| `outputs/model/recommender_artifacts.pkl` | Pickled bundle of the trained models + cleaned data, consumed by the web app |

**Expected console output (truncated):**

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

**Verify everything was created:**

```bash
ls outputs/tables outputs/figures outputs/model
```

You should see all the files from the table above.

---

## 10. Step 3 — Launch the web application

```bash
streamlit run src/03_app.py
```

This starts a small local web server and, after a couple of seconds,
opens your default browser at `http://localhost:8501`. If the browser
does not open automatically, paste that URL into it manually.

**What you will see, top to bottom:**

1. The title **"Hybrid Movie Recommendation System"**.
2. A **dropdown** listing the 610 user IDs. Pick any one (try `1`
   first).
3. A **slider** to choose how many recommendations to display (5 – 20,
   default 10).
4. A table titled **"Movies already rated by this user"** showing
   that user's top 20 movies in the training set — useful for getting
   a sense of the user's taste before judging the recommendations.
5. A table titled **"Recommended new movies"** with the top-N
   recommendations. Each row shows:
   - `movieId`, `title`, `genres`
   - `content_score` — what the content model alone predicts
   - `collaborative_score` — what the CF model alone predicts
   - `hybrid_score` — the final weighted score used for ranking

Try changing the selected user and watch the recommendations update in
real time.

**To stop the app:** click back into the VS Code terminal and press
`Ctrl+C`. The browser tab can then be closed.

**Headless verification** (useful if your environment has no browser,
for example on a server). Run from the project root with the venv
active:

```bash
python -c "
import sys
sys.path.insert(0, 'src')
from streamlit.testing.v1 import AppTest
at = AppTest.from_file('src/03_app.py', default_timeout=60).run()
assert at.exception == [], at.exception
print('Title:        ', [e.value for e in at.title])
print('Subheaders:   ', [e.value for e in at.subheader])
print('User count:   ', len(at.selectbox[0].options))
print('Recommend rows:', len(at.dataframe[1].value))
print('Columns:      ', list(at.dataframe[1].value.columns))
"
```

Expected output:

```
Title:         ['Hybrid Movie Recommendation System']
Subheaders:    ['Movies already rated by this user', 'Recommended new movies', 'How to read the scores']
User count:    610
Recommend rows: 10
Columns:       ['movieId', 'title', 'genres', 'content_score', 'collaborative_score', 'hybrid_score']
```

---

## 11. How each algorithm works (in detail)

### 11.1 Content-based recommendation — worked example

Imagine three movies and one user:

```
Movie A: Action | Adventure              (user rated 5)
Movie B: Action | Sci-Fi                 (user rated 4)
Movie C: Romance | Drama                 (user has not seen it)
Movie D: Action | Thriller               (user has not seen it)
```

Because the user gave 5 stars to one Action / Adventure movie and 4
stars to another Action / Sci-Fi movie, the user's *taste profile* will
have heavy weight on the **Action** dimension and some weight on
**Adventure** and **Sci-Fi**, but **zero** weight on Romance, Drama,
or Thriller.

Now scoring the two unseen candidates:

- **Movie C** shares no genres with anything the user liked →
  cosine similarity ≈ 0 → low score.
- **Movie D** shares the *Action* dimension → cosine similarity is
  fairly high → a higher score.

So the content model recommends D over C, purely on the basis of
genre overlap.

### 11.2 Collaborative filtering — worked example

Imagine four users:

```
User 1 rated Movie A: 5,  Movie B: 4,  Movie C: ?
User 2 rated Movie A: 5,  Movie B: 5,  Movie C: 5
User 3 rated Movie A: 1,  Movie B: 2,  Movie C: 1
User 4 rated Movie A: 5,  Movie B: 5,  Movie C: ?
```

Users 1, 2 and 4 clearly form a cluster — they all love Movies A and
B. User 2 also loves Movie C. By analogy the model should predict that
Users 1 and 4 will probably love Movie C as well, while User 3 (who
hated A and B) will hate it.

That is exactly what the matrix-factorization model learns: it pushes
the fingerprints of Users 1, 2, 4 close together (in the 24-dimensional
fingerprint space), pulls User 3 away, and arranges the movie
fingerprints so that the dot products reproduce the observed ratings.
The prediction for User 1 on Movie C then comes out high.

Plugging in some made-up numbers:

```
global_mean   = 3.5
user_bias     = 0.3      (this particular user tends to rate slightly above average)
movie_bias    = 0.2      (this particular movie is slightly above-average loved)
user_vector · movie_vector = 0.4

predicted_rating = 3.5 + 0.3 + 0.2 + 0.4 = 4.4
```

### 11.3 The hybrid — worked example

Suppose for a candidate movie the two underlying models predict:

```
collaborative_score  =  4.2
content_score        =  3.8

hybrid_score  =  0.65 × 4.2  +  0.35 × 3.8
              =  2.73 + 1.33
              =  4.06
```

The hybrid lands between the two — that is the whole point. Whenever
the two models agree, the hybrid agrees more confidently. Whenever
they disagree (because, say, the user's history is too sparse for CF
to be confident), the hybrid averages out some of the noise.

---

## 12. How the evaluation metrics work

### 12.1 RMSE (Root Mean Squared Error)

```
RMSE  =  sqrt( mean( (actual − predicted)² ) )
```

Example:

```
actual ratings    :  5   3
predicted ratings :  4   4

errors            :  1  −1
squared errors    :  1   1
mean squared      :  1
RMSE              :  1.0
```

Lower is better. RMSE punishes large errors more than small ones
(because the error is squared before averaging).

### 12.2 MAE (Mean Absolute Error)

```
MAE  =  mean( |actual − predicted| )
```

Using the same example:

```
absolute errors  :  1   1
MAE              :  1.0
```

Lower is better. MAE treats all errors equally — no extra penalty for
large ones.

### 12.3 Precision@K

*"Of the K items I recommended, how many were actually good?"*

```
Precision@K  =  (relevant items in the top K)  ÷  K
```

Example with K = 5 and 2 of the 5 recommendations actually relevant:

```
Precision@5  =  2 / 5  =  0.40
```

Higher is better.

### 12.4 Recall@K

*"Of all the items I should have recommended, how many did I actually
recommend in the top K?"*

```
Recall@K  =  (relevant items in the top K)  ÷  (total relevant test items)
```

Example: 2 relevant items appeared in the top 5, but 4 relevant items
existed overall:

```
Recall@5  =  2 / 4  =  0.50
```

Higher is better.

### 12.5 F1@K

A single number that combines Precision and Recall (their harmonic
mean):

```
F1@K  =  2 × Precision@K × Recall@K  ÷  (Precision@K + Recall@K)
```

Continuing the example:

```
F1@5  =  2 × 0.40 × 0.50  ÷  (0.40 + 0.50)
      =  0.40 / 0.90
      ≈  0.444
```

Higher is better. F1 is high only when *both* Precision and Recall are
high — a model that wins on one and loses on the other will get a
mediocre F1.

---

## 13. Latest results from this repository

The numbers below come from the most recent run of
`src/02_train_evaluate.py` on this repository, with `random_state=42`
on `MovieLens latest-small` (100,836 ratings, 610 users, 9,742 movies).

**Rating prediction (lower is better):**

| Model                   | RMSE       | MAE        |
|-------------------------|-----------:|-----------:|
| Content-based           | 1.169      | 0.901      |
| Collaborative filtering | **0.865**  | **0.666**  |
| Hybrid                  | 0.894      | 0.675      |

**Top-10 ranking quality (higher is better):**

| Model                   | Precision@10 | Recall@10   | F1@10       |
|-------------------------|-------------:|------------:|------------:|
| Content-based           | 0.006        | 0.005       | 0.005       |
| Collaborative filtering | 0.030        | 0.022       | 0.020       |
| Hybrid                  | **0.039**    | **0.027**   | **0.025**   |

**How to read these:**

- **Collaborative filtering wins point-estimate accuracy** (RMSE / MAE).
  That is expected — it is trained directly to minimise squared
  prediction error.
- **The hybrid wins top-10 ranking quality** (Precision / Recall / F1).
  Mixing in genre-based content scores diversifies the top of the
  ranked list with movies that share the user's taste, which is what
  the ranking metrics reward.
- **Content alone is the weakest model** on both fronts — genre is
  too coarse a signal on its own; many movies share the same genre
  cocktail but vary wildly in quality and feel.

---

## 14. Configuration knobs

If you want to experiment, the most useful knobs to tune (without
touching the model code itself) are:

| Knob | File and line | Default | Effect |
|---|---|---:|---|
| `CF_WEIGHT` | [src/02_train_evaluate.py:31](src/02_train_evaluate.py#L31) | `0.65` | Weight of CF in the hybrid. `0.0` = pure content, `1.0` = pure CF. |
| `TOP_K` | [src/02_train_evaluate.py:32](src/02_train_evaluate.py#L32) | `10` | K used in Precision@K / Recall@K / F1@K and the per-user recommendations. |
| `n_factors` | argument of `train_matrix_factorization` | `24` | Size of the CF user/movie fingerprints. Higher = more capacity, more overfitting risk. |
| `n_epochs` | argument of `train_matrix_factorization` | `25` | Number of SGD passes over the training data. |
| `learning_rate` | argument of `train_matrix_factorization` | `0.01` | SGD step size. |
| `regularization` | argument of `train_matrix_factorization` | `0.04` | L2 penalty that keeps biases and factors small. |
| `random_state` | argument of `split_train_test_by_user` | `42` | Seed for the train/test split and SGD shuffles. |
| `test_fraction` | argument of `split_train_test_by_user` | `0.2` | Per-user share of ratings held out for evaluation. |
| `relevant_threshold` | argument of `ranking_metrics_at_k` | `4.0` | Minimum rating treated as "relevant" for the ranking metrics. |

After changing any of these, re-run `python src/02_train_evaluate.py`
and the metrics, tables, figures, and pickled model will all be
regenerated.

---

## 15. Reproducibility

- Every source of randomness is seeded with `random_state=42` (NumPy's
  `default_rng` is used for both the train/test split and the SGD
  shuffles).
- Re-running `python src/02_train_evaluate.py` on the same Python /
  NumPy version produces the same metrics bit-for-bit.
- The bundle in `outputs/model/recommender_artifacts.pkl` is
  self-contained: it stores the trained collaborative-filtering model,
  the trained content-based model, the cleaned movies table, and the
  train/test splits. The web app uses that file directly, so the app
  can be run without retraining.

---

## 16. Troubleshooting

| Symptom | What to do |
|---|---|
| `FileNotFoundError: ratings.csv` when training | Section 8 was skipped. Run `python src/01_download_data.py`. |
| `Model file not found` in the web app | Section 9 was skipped. Run `python src/02_train_evaluate.py`. |
| `ModuleNotFoundError: streamlit` (or numpy, pandas, ...) | The venv is not active, or `pip install -r requirements.txt` failed. Re-activate the venv and re-install. |
| Terminal prompt does not start with `(.venv)` | The venv is not active. On macOS / Linux run `source .venv/bin/activate`; on Windows `\.venv\Scripts\Activate.ps1`. |
| The Streamlit page is blank | Hard-refresh the browser (`Cmd+Shift+R` or `Ctrl+F5`); if that does not help, kill the server with `Ctrl+C` and re-launch. |
| Training takes well under a minute and the metrics look random | The ratings file is probably truncated. Confirm with `wc -l data/raw/ml-latest-small/ratings.csv` — the count should be ~100,837 (one row is the header). |
| Want to tweak hyperparameters | Edit the constants in `src/02_train_evaluate.py` listed in Section 14, then re-run that script. |

---

## 17. Before submission

Once you have:

- read through the code and the explanations in Sections 8 – 12,
- run the three scripts end to end,
- inspected the metrics in `outputs/tables/` and the figures in
  `outputs/figures/`,
- launched the web application and confirmed the recommendations make
  sense for a few different users,

the project is ready to submit — except for one personal step you must
do yourself: **fill in your own name on the two deliverable documents**.
They currently contain placeholder text.

1. Open [report/Part_II_Report.docx](report/Part_II_Report.docx) in
   Microsoft Word (or any editor that handles `.docx` files — Google
   Docs, LibreOffice Writer, Apple Pages all work).
   On the cover page, find the line
   `Students: AM1 Name Surname, AM2 Name Surname` and replace it with
   your full name(s) and student registration number(s). Update the
   date on the line below if you wish. Save the file.

2. Open [presentation/Part_II_Presentation.pptx](presentation/Part_II_Presentation.pptx)
   in Microsoft PowerPoint (or Keynote / LibreOffice Impress / Google
   Slides). On slide 1, find the subtitle line
   `Student names and AM numbers` and replace it with your name(s) and
   registration number(s). Save the file.

After doing both, the report and presentation correctly identify you as
the author and the project is ready to hand in.
