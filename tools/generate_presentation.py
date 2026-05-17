from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "outputs" / "figures"
PRESENTATION_PATH = ROOT / "presentation" / "Part_II_Presentation.pptx"


def add_title_slide(prs: Presentation, title: str, subtitle: str) -> None:
    layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(layout)

    slide.shapes.title.text = title
    slide.placeholders[1].text = subtitle


def add_bullet_slide(prs: Presentation, title: str, bullets: list[str]) -> None:
    layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(layout)

    slide.shapes.title.text = title

    body = slide.placeholders[1].text_frame
    body.text = bullets[0]

    for bullet in bullets[1:]:
        paragraph = body.add_paragraph()
        paragraph.text = bullet
        paragraph.level = 0


def add_image_slide(
    prs: Presentation,
    title: str,
    image_paths: list[Path],
    caption: str | None = None,
) -> None:
    layout = prs.slide_layouts[5]
    slide = prs.slides.add_slide(layout)

    slide.shapes.title.text = title

    slide_width = prs.slide_width
    slide_height = prs.slide_height

    if len(image_paths) == 1:
        image_width = Inches(7.0)
        left = (slide_width - image_width) // 2
        top = Inches(1.8)
        slide.shapes.add_picture(
            str(image_paths[0]),
            left,
            top,
            width=image_width,
        )
    else:
        image_width = Inches(4.5)
        total_width = image_width * len(image_paths) + Inches(0.3) * (len(image_paths) - 1)
        left_start = (slide_width - total_width) // 2

        for i, image_path in enumerate(image_paths):
            left = left_start + (image_width + Inches(0.3)) * i
            top = Inches(2.0)
            slide.shapes.add_picture(
                str(image_path),
                left,
                top,
                width=image_width,
            )

    if caption:
        caption_top = slide_height - Inches(0.7)
        caption_box = slide.shapes.add_textbox(
            Inches(0.5),
            caption_top,
            slide_width - Inches(1.0),
            Inches(0.5),
        )
        caption_frame = caption_box.text_frame
        caption_frame.text = caption

        for paragraph in caption_frame.paragraphs:
            paragraph.alignment = PP_ALIGN.CENTER

            for run in paragraph.runs:
                run.font.size = Pt(12)
                run.font.italic = True


def main() -> None:
    PRESENTATION_PATH.parent.mkdir(parents=True, exist_ok=True)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    add_title_slide(
        prs,
        "Hybrid Recommendation System",
        "MovieLens Dataset\nStudent names and AM numbers",
    )

    add_bullet_slide(
        prs,
        "Assignment objective",
        [
            "Goal: Build a hybrid recommendation system.",
            "The system combines:",
            "    • Content-based recommendation",
            "    • Collaborative filtering",
        ],
    )

    add_bullet_slide(
        prs,
        "Dataset",
        [
            "Dataset: MovieLens latest-small",
            "Files used:",
            "    • ratings.csv",
            "    • movies.csv",
            "Main fields:",
            "    • userId, movieId, rating, title, genres",
        ],
    )

    add_bullet_slide(
        prs,
        "Preprocessing",
        [
            "Cleaning steps:",
            "    • Removed missing values",
            "    • Removed invalid ratings (outside 0.5 to 5.0)",
            "    • Removed duplicate user-movie ratings",
            "    • Kept only movies present in movies.csv",
            "    • Split ratings into train and test sets by user",
        ],
    )

    add_bullet_slide(
        prs,
        "Content-based model",
        [
            "Uses movie genres.",
            "Steps:",
            "    1. Convert genres to TF-IDF vectors.",
            "    2. Build a user profile from liked movies (rating ≥ 4).",
            "    3. Score candidate movies by genre similarity.",
        ],
    )

    add_bullet_slide(
        prs,
        "Collaborative filtering model",
        [
            "Uses user-rating patterns.",
            "Method: Matrix factorization (SGD).",
            "Prediction:",
            "    global_mean + user_bias + movie_bias + user_vector · movie_vector",
        ],
    )

    add_bullet_slide(
        prs,
        "Hybrid model",
        [
            "Final score:",
            "    hybrid_score = 0.65 × collaborative_score + 0.35 × content_score",
            "Combines item information with rating-pattern information.",
        ],
    )

    add_image_slide(
        prs,
        "Evaluation",
        [
            FIGURE_DIR / "rmse_mae_comparison.png",
            FIGURE_DIR / "ranking_metrics_at_10.png",
        ],
        caption="Models compared with RMSE, MAE, Precision@10, Recall@10, F1@10.",
    )

    add_bullet_slide(
        prs,
        "Application",
        [
            "Built with Streamlit.",
            "The app allows the user to select a userId.",
            "It displays already rated movies.",
            "It recommends new movies ranked by hybrid score.",
            "Run: streamlit run src/03_app.py",
        ],
    )

    add_bullet_slide(
        prs,
        "Conclusions",
        [
            "The project implemented all required components.",
            "The hybrid model combines item information and user-rating patterns.",
            "Best rating prediction (RMSE/MAE): Collaborative filtering.",
            "Best top-10 ranking (Precision/Recall/F1@10): Hybrid.",
            "The application demonstrates recommendations for representative users.",
        ],
    )

    prs.save(PRESENTATION_PATH)
    print(f"Saved presentation: {PRESENTATION_PATH}")
    print(f"Number of slides: {len(prs.slides)}")


if __name__ == "__main__":
    main()
