"""Central configuration: file paths and shared constants."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "sample_reviews.csv"
MODEL_PATH = BASE_DIR / "models" / "review_nb_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

TEXT_COLUMNS = ["review_title", "review_text", "product_category"]
TARGET_COLUMN = "is_fake"      # 0 = genuine, 1 = fake
RANDOM_STATE = 42
