"""Reusable deterministic feature engineering for both training and inference."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES = [
    "forecast_irradiance", "cloud_cover", "module_temperature",
    "soiling_index", "inverter_efficiency", "available_capacity",
    "shading_fraction", "rain_expected",
]

def engineer_features(frame: pd.DataFrame, feature_set: str = "extended") -> pd.DataFrame:
    """Create engineered features without target, noise, or simulation equation."""
    x = frame[RAW_FEATURES].copy()
    x["irradiance_after_clouds"] = (
        x["forecast_irradiance"] * (1 - x["cloud_cover"] / 100.0)
    )
    x["thermal_stress"] = (x["module_temperature"] - 25).clip(lower=0)
    x["clean_unshaded_factor"] = (
        (1 - x["soiling_index"] / 100.0)
        * (1 - x["shading_fraction"] / 100.0)
    )
    x["capacity_times_irradiance"] = (
        x["available_capacity"] * x["forecast_irradiance"] / 1000.0
    )
    if feature_set == "basic":
        return x[RAW_FEATURES + ["irradiance_after_clouds", "thermal_stress"]]
    if feature_set == "extended":
        return x
    raise ValueError("feature_set must be 'basic' or 'extended'")

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Pickle-safe sklearn transformer shared by training and inference."""
    def __init__(self, feature_set="extended"):
        self.feature_set = feature_set

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return engineer_features(X, self.feature_set)
