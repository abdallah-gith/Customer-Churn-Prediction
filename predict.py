"""Score customers with the saved pipeline.

Usage:  python predict.py customers.csv
The CSV needs the original Telco columns (customerID and Churn are optional).
"""
import json
from pathlib import Path
import sys

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import churn_features  # noqa: F401  (needed so the pipeline can be unpickled)


def load_threshold(metadata_path: Path, default: float = 0.31) -> float:
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return float(metadata.get("decision_threshold", default))
    return default


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <customers.csv>", file=sys.stderr)
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    if not csv_path.exists():
        print(f"Input file not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    model_path = BASE_DIR / "models" / "churn_pipeline.pkl"
    if not model_path.exists():
        model_path = BASE_DIR / "application" / "churn_pipeline.pkl"

    metadata_path = BASE_DIR / "models" / "model_metadata.json"
    if not metadata_path.exists():
        metadata_path = BASE_DIR / "application" / "model_metadata.json"

    threshold = load_threshold(metadata_path)
    pipe = joblib.load(model_path)

    data = pd.read_csv(csv_path)
    data["churn_probability"] = pipe.predict_proba(data)[:, 1].round(3)
    data["will_churn"] = (data["churn_probability"] >= threshold).astype(int)
    cols = [c for c in ["customerID"] if c in data] + ["churn_probability", "will_churn"]
    print(f"Using model: {model_path.name} | threshold: {threshold:.2f}")
    print(data[cols].sort_values("churn_probability", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
