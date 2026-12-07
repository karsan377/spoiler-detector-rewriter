"""Download the IMDb Spoiler Dataset (Misra, Kaggle) into data/raw/.

Usage (from the repo root):
    python scripts/download_data.py

Produces:
    data/raw/IMDB_movie_details.json   (1,572 movies, JSON lines)
    data/raw/IMDB_reviews.json         (573,913 reviews, JSON lines, ~950 MB)
"""

import shutil
from pathlib import Path

import kagglehub

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"


def main() -> None:
    cache_path = Path(kagglehub.dataset_download("rmisra/imdb-spoiler-dataset"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for src in cache_path.glob("*.json"):
        dst = RAW_DIR / src.name
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            print(f"exists, skipping: {dst}")
            continue
        shutil.copy2(src, dst)
        print(f"copied: {dst}")


if __name__ == "__main__":
    main()
