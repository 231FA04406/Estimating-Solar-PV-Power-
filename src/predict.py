"""Batch prediction: python -m src.predict --input input.csv --output predictions.csv"""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from src.features import RAW_FEATURES

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    missing = [c for c in RAW_FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    if (data["forecast_irradiance"] < 0).any():
        raise ValueError("forecast_irradiance must not be below zero")
    if (data["inverter_efficiency"] > 99).any():
        raise ValueError("inverter_efficiency must not exceed 99")
    model = joblib.load(ROOT / "models" / "final_pipeline.joblib")
    output = pd.DataFrame({
        "record_id": data["record_id"] if "record_id" in data else range(1, len(data)+1),
        "prediction": model.predict(data[RAW_FEATURES]).clip(min=0),
    })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Saved {len(output)} predictions to {args.output}")

if __name__ == "__main__":
    main()
