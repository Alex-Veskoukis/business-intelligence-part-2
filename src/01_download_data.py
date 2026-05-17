from __future__ import annotations

import zipfile
from pathlib import Path
from urllib.request import urlretrieve


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "ml-latest-small.zip"
DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not ZIP_PATH.exists():
        print("Downloading MovieLens latest-small dataset...")
        urlretrieve(DATA_URL, ZIP_PATH)
    else:
        print("Zip file already exists. Skipping download.")

    output_folder = RAW_DIR / "ml-latest-small"

    if not output_folder.exists():
        print("Unzipping dataset...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zip_file:
            zip_file.extractall(RAW_DIR)
    else:
        print("Dataset folder already exists. Skipping unzip.")

    expected_files = ["ratings.csv", "movies.csv", "tags.csv", "links.csv"]

    for filename in expected_files:
        path = output_folder / filename

        if path.exists():
            print(f"Found: {path}")
        else:
            print(f"Missing: {path}")

    print("Dataset is ready.")


if __name__ == "__main__":
    main()
