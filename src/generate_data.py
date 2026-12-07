"""Generate the exact synthetic solar PV datasets required by SET 10."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

RANGES = {
    "forecast_irradiance": (100, 1100),
    "cloud_cover": (0, 100),
    "module_temperature": (20, 75),
    "soiling_index": (0, 25),
    "inverter_efficiency": (85, 99),
    "available_capacity": (100, 500),
    "shading_fraction": (0, 35),
}

def generate_dataset(n: int, seed: int, version: str) -> pd.DataFrame:
    """Generate independent normalized draws, then map them to physical units."""
    rng = np.random.default_rng(seed)
    z = {name: rng.uniform(0, 1, n) for name in "abcdefgh"}
    z["h"] = rng.binomial(1, 0.5, n).astype(float)

    # V2 represents changed/monsoon-like operating conditions.
    if version.upper() == "V2":
        z["a"] = rng.uniform(0, 0.75, n)
        z["b"] = rng.uniform(0.25, 1.0, n)
        z["g"] = rng.uniform(0.25, 1.0, n)
        z["c"] = rng.uniform(0, 0.75, n)

    # Convert normalized values into the required physical input columns.
    physical = {}
    mapping = {
        "a": "forecast_irradiance",
        "b": "cloud_cover",
        "c": "module_temperature",
        "d": "soiling_index",
        "e": "inverter_efficiency",
        "f": "available_capacity",
        "g": "shading_fraction",
    }
    for key, col in mapping.items():
        low, high = RANGES[col]
        values = low + z[key] * (high - low)
        if col == "available_capacity":
            values = np.rint(values)  # capacity is an integer count/value
            # Recompute normalized value after integer rounding, as specified.
            z[key] = (values - low) / (high - low)
        physical[col] = values
    physical["rain_expected"] = z["h"].astype(int)

    a, b, c, d, e, f, g, h = (z[k] for k in "abcdefgh")
    mean_response = (
        (100 + 400 * f)
        * (0.1 + 0.9 * a)
        * (1 - 0.4 * b)
        * (1 - 0.2 * c)
        * (1 - 0.25 * d)
        * (0.85 + 0.14 * e)
        * (1 - 0.35 * g)
        * (1 - 0.08 * h)
    )
    # Independent Gaussian noise for every record.
    target = np.maximum(0, mean_response + rng.normal(0, 9, n))

    df = pd.DataFrame(physical)
    df.insert(0, "record_id", [f"{version.lower()}_{i:04d}" for i in range(1, n + 1)])
    df["solar_output_kw"] = target
    return df

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    v1 = generate_dataset(800, 42, "V1")
    v2 = generate_dataset(400, 43, "V2")
    v1.to_csv(RAW_DIR / "solar_v1.csv", index=False)
    v2.to_csv(RAW_DIR / "solar_v2.csv", index=False)
    print(f"Saved V1: {len(v1)} records; V2: {len(v2)} records")
    print(f"V1 mean output: {v1.solar_output_kw.mean():.2f} kW")
    print(f"V2 mean output: {v2.solar_output_kw.mean():.2f} kW")

if __name__ == "__main__":
    main()
