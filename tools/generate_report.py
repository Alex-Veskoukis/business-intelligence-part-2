from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "outputs" / "tables"
FIGURE_DIR = ROOT / "outputs" / "figures"
REPORT_PATH = ROOT / "report" / "Part_II_Report.docx"


def add_heading(doc: Document, text: str, level: int) -> None:
    doc.add_heading(text, level=level)


def add_paragraph(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph(text)
    paragraph.paragraph_format.space_after = Pt(6)


def add_code_block(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(text)
    run.font.name = "Courier New"
    run.font.size = Pt(10)
    paragraph.paragraph_format.left_indent = Inches(0.25)


def add_csv_as_table(doc: Document, csv_path: Path) -> None:
    df = pd.read_csv(csv_path)

    table = doc.add_table(rows=1 + len(df), cols=len(df.columns))
    table.style = "Light Grid Accent 1"

    for col_idx, column_name in enumerate(df.columns):
        cell = table.rows[0].cells[col_idx]
        cell.text = str(column_name)

        for run in cell.paragraphs[0].runs:
            run.bold = True

    for row_idx, row in enumerate(df.itertuples(index=False), start=1):
        for col_idx, value in enumerate(row):
            if isinstance(value, float):
                text = f"{value:.4f}" if abs(value) < 100 else f"{value:.2f}"
            else:
                text = str(value)

            table.rows[row_idx].cells[col_idx].text = text


def add_figure(doc: Document, image_path: Path, caption: str) -> None:
    doc.add_picture(str(image_path), width=Inches(5.5))

    last_paragraph = doc.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    caption_paragraph = doc.add_paragraph(caption)
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for run in caption_paragraph.runs:
        run.italic = True
        run.font.size = Pt(9)


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    rating_metrics = pd.read_csv(TABLE_DIR / "rating_prediction_metrics.csv")
    ranking_metrics = pd.read_csv(TABLE_DIR / "ranking_metrics_at_10.csv")

    best_rmse_model = rating_metrics.loc[rating_metrics["RMSE"].idxmin(), "model"]
    best_mae_model = rating_metrics.loc[rating_metrics["MAE"].idxmin(), "model"]
    best_f1_model = ranking_metrics.loc[ranking_metrics["F1@10"].idxmax(), "model"]
    best_precision_model = ranking_metrics.loc[ranking_metrics["Precision@10"].idxmax(), "model"]
    best_recall_model = ranking_metrics.loc[ranking_metrics["Recall@10"].idxmax(), "model"]

    hybrid_row = ranking_metrics[ranking_metrics["model"] == "Hybrid"].iloc[0]
    cf_row = ranking_metrics[ranking_metrics["model"] == "Collaborative filtering"].iloc[0]

    hybrid_beats_cf_in_ranking = hybrid_row["F1@10"] > cf_row["F1@10"]
    improvement_verdict = "improved" if hybrid_beats_cf_in_ranking else "did not improve"

    doc = Document()

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    title = doc.add_heading("Part II — Hybrid Recommendation System", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_paragraph(doc, "Course: Data Warehouses and Business Intelligence")
    add_paragraph(doc, "Project: Part II")
    add_paragraph(doc, "Topic: 2.2 — Implementation of a Recommendation System")
    add_paragraph(doc, "Students: AM1 Name Surname, AM2 Name Surname")
    add_paragraph(doc, "Date: 15/06/2026")

    doc.add_page_break()

    add_heading(doc, "1. Introduction", level=1)
    add_paragraph(
        doc,
        "The objective of this project is to implement a hybrid recommendation system. "
        "The system combines a content-based model and a collaborative filtering model. "
        "The final system recommends movies to users based on historical ratings and movie genres.",
    )

    add_heading(doc, "2. Dataset", level=1)
    add_paragraph(
        doc,
        "The dataset used is MovieLens latest-small. "
        "It contains user ratings for movies, movie titles, genres, tags, and external identifiers. "
        "For this implementation, ratings.csv and movies.csv were used. "
        "ratings.csv contains userId, movieId, rating, and timestamp. "
        "movies.csv contains movieId, title, and genres.",
    )
    add_heading(doc, "Dataset summary", level=2)
    add_csv_as_table(doc, TABLE_DIR / "dataset_summary.csv")

    add_heading(doc, "3. Preprocessing", level=1)
    add_paragraph(doc, "The preprocessing procedure included the following steps:")

    preprocessing_steps = [
        "Rows with missing userId, movieId, or rating were removed.",
        "userId and movieId were converted to integers.",
        "rating was converted to a decimal number.",
        "Ratings outside the valid range 0.5 to 5.0 were removed.",
        "Duplicate user-movie ratings were removed by keeping the last available rating.",
        "Movies with missing title or genre information were removed.",
        "Ratings for movies not present in movies.csv were removed.",
        "The data were split into training and test sets by user.",
    ]

    for step in preprocessing_steps:
        doc.add_paragraph(step, style="List Number")

    add_figure(
        doc,
        FIGURE_DIR / "rating_distribution.png",
        "Figure 1. Distribution of ratings in the MovieLens latest-small dataset.",
    )

    add_heading(doc, "4. Content-based model", level=1)
    add_paragraph(
        doc,
        "The content-based model uses movie genres as item features. "
        "The genres were transformed into numerical vectors using TF-IDF. "
        "For each user, a user profile was created from the genres of movies rated 4.0 or higher. "
        "Candidate movies were scored by similarity to the user's profile.",
    )
    add_paragraph(doc, "Score formula:")
    add_code_block(
        doc,
        "content_score(user, movie) = user_mean_rating + 1.5 × genre_similarity(user, movie)",
    )

    add_heading(doc, "5. Collaborative filtering model", level=1)
    add_paragraph(
        doc,
        "The collaborative filtering model uses matrix factorization. "
        "The model learns hidden vectors for users and movies. "
        "The predicted rating is calculated from the global mean rating, user bias, movie bias, "
        "and the dot product between the user vector and the movie vector.",
    )
    add_paragraph(doc, "Prediction formula:")
    add_code_block(
        doc,
        "predicted_rating = global_mean + user_bias + movie_bias + user_vector · movie_vector",
    )

    add_heading(doc, "6. Hybrid model", level=1)
    add_paragraph(
        doc,
        "The hybrid model combines the collaborative filtering prediction and the content-based prediction. "
        "The collaborative filtering model receives weight 0.65. "
        "The content-based model receives weight 0.35.",
    )
    add_paragraph(doc, "Hybrid score formula:")
    add_code_block(
        doc,
        "hybrid_score = 0.65 × collaborative_score + 0.35 × content_score",
    )

    add_heading(doc, "7. Evaluation", level=1)
    add_paragraph(
        doc,
        "The models were evaluated in two ways. "
        "First, rating prediction accuracy was measured with RMSE and MAE. "
        "Second, top-10 recommendation quality was measured with Precision@10, Recall@10, and F1@10. "
        "The hybrid model was compared against the content-based model and the collaborative filtering model.",
    )

    add_heading(doc, "Rating prediction metrics", level=2)
    add_csv_as_table(doc, TABLE_DIR / "rating_prediction_metrics.csv")
    add_figure(
        doc,
        FIGURE_DIR / "rmse_mae_comparison.png",
        "Figure 2. RMSE and MAE comparison across the three models.",
    )

    add_heading(doc, "Top-10 ranking metrics", level=2)
    add_csv_as_table(doc, TABLE_DIR / "ranking_metrics_at_10.csv")
    add_figure(
        doc,
        FIGURE_DIR / "ranking_metrics_at_10.png",
        "Figure 3. Precision@10, Recall@10, and F1@10 across the three models.",
    )

    add_heading(doc, "Conclusion from the evaluation", level=2)
    add_paragraph(
        doc,
        f"According to RMSE, the best rating prediction model was {best_rmse_model}. "
        f"According to MAE, the best rating prediction model was {best_mae_model}. "
        f"According to Precision@10, the best model was {best_precision_model}. "
        f"According to Recall@10, the best model was {best_recall_model}. "
        f"According to F1@10, the best top-10 recommendation model was {best_f1_model}. "
        f"The hybrid model {improvement_verdict} over the two basic models on the ranking task. "
        "A possible explanation is that the hybrid model combines genre information with rating-pattern information, "
        "which broadens the candidate set considered for ranking but adds noise to point-estimate ratings.",
    )

    add_heading(doc, "8. Recommendation application", level=1)
    add_paragraph(
        doc,
        "A web application was implemented using Streamlit. "
        "The application allows the user to select a representative user from the MovieLens dataset. "
        "It displays movies already rated by the selected user. "
        "It then displays recommended new movies ranked by the hybrid score.",
    )
    add_paragraph(doc, "Run the application with:")
    add_code_block(doc, "streamlit run src/03_app.py")
    add_paragraph(
        doc,
        "Insert here screenshots of: the app title, the user dropdown, the rated movies table, "
        "and the recommended movies table.",
    )

    add_heading(doc, "9. Representative users", level=1)
    add_paragraph(
        doc,
        "Three representative users were selected: the user with the smallest userId, "
        "a user near the median userId, and the user with the largest userId. "
        "For each user, the system generated ten recommended movies. "
        "The recommended movies were not already rated by the user in the training set.",
    )

    recommendation_files = sorted(TABLE_DIR.glob("recommendations_user_*.csv"))

    for csv_path in recommendation_files:
        user_id = csv_path.stem.replace("recommendations_user_", "")
        add_heading(doc, f"Top-10 recommendations for user {user_id}", level=2)
        add_csv_as_table(doc, csv_path)

    doc.save(REPORT_PATH)
    print(f"Saved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
