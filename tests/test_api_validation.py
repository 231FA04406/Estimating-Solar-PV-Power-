import pytest
from pydantic import ValidationError
from src.api import SolarInput

def valid_payload():
    return {
        "record_id": "test_1",
        "forecast_irradiance": 800,
        "cloud_cover": 20,
        "module_temperature": 45,
        "soiling_index": 5,
        "inverter_efficiency": 97,
        "available_capacity": 350,
        "shading_fraction": 10,
        "rain_expected": 0,
    }

def test_valid_input_is_accepted():
    item = SolarInput(**valid_payload())
    assert item.forecast_irradiance == 800

def test_negative_irradiance_is_rejected():
    payload = valid_payload()
    payload["forecast_irradiance"] = -1
    with pytest.raises(ValidationError):
        SolarInput(**payload)

def test_efficiency_above_99_is_rejected():
    payload = valid_payload()
    payload["inverter_efficiency"] = 99.1
    with pytest.raises(ValidationError):
        SolarInput(**payload)
