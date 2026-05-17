# Part II — Hybrid Recommendation System

## Topic

Topic 2.2 — Implementation of a Recommendation System.

## Dataset

MovieLens latest-small.

Files used:

- ratings.csv
- movies.csv

## How to run

Create and activate a Python virtual environment.

Install dependencies:

```bash
pip install -r requirements.txt
```

Download data:

```bash
python src/01_download_data.py
```

Train and evaluate models:

```bash
python src/02_train_evaluate.py
```

Run the web application:

```bash
streamlit run src/03_app.py
```

## Outputs

Tables are saved in:

```text
outputs/tables
```

Figures are saved in:

```text
outputs/figures
```

The trained model is saved in:

```text
outputs/model/recommender_artifacts.pkl
```
