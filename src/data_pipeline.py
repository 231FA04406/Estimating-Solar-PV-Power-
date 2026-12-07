"""Split each dataset independently and export reusable engineered feature files."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from src.features import engineer_features

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
STORE = ROOT / "feature_store"

def split_one(df: pd.DataFrame, version: str):
    # First isolate 20% locked test; then take 25% of remaining 80% for validation.
    train_val, test = train_test_split(df, test_size=0.20, random_state=21)
    train, val = train_test_split(train_val, test_size=0.25, random_state=21)
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        part.to_csv(SPLITS / f"{version}_{name}.csv", index=False)

def main():
    SPLITS.mkdir(parents=True, exist_ok=True)
    STORE.mkdir(parents=True, exist_ok=True)
    all_features = []
    for version in ("v1", "v2"):
        df = pd.read_csv(RAW / f"solar_{version}.csv")
        split_one(df, version)
        engineered = engineer_features(df, "extended")
        engineered.insert(0, "record_id", df["record_id"].values)
        engineered["solar_output_kw"] = df["solar_output_kw"].values
        engineered["data_version"] = version.upper()
        all_features.append(engineered)
    pd.concat(all_features, ignore_index=True).to_csv(
        STORE / "solar_feature_store.csv", index=False
    )
    print("Created 60/20/20 splits and reusable feature store.")

if __name__ == "__main__":
    main()
