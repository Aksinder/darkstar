"""Zero is a weather reading, not a missing one."""

from datetime import datetime, timedelta

import pandas as pd
import pytest
import pytz

from ml.price_features import build_price_features_batch

START = datetime(2026, 1, 15, 2, 0, tzinfo=pytz.UTC)


def _features(row):
    weather = pd.DataFrame([row], index=pd.DatetimeIndex([START]))
    return build_price_features_batch(
        START, START + timedelta(minutes=15), 1, weather_df=weather
    ).iloc[0]


@pytest.mark.parametrize(
    "names",
    [
        ("temperature_c", "cloud_cover", "radiation_wm2"),
        ("temp_c", "cloud_cover_pct", "shortwave_radiation_w_m2"),
    ],
)
def test_zero_weather_is_kept(names):
    out = _features({"wind_index": 0.0, **dict.fromkeys(names, 0.0)})
    for column in ("wind_index", "temperature_c", "cloud_cover", "radiation_wm2"):
        assert out[column] == 0.0, column


def test_absent_weather_is_still_missing():
    out = _features({"wind_index": 5.0})
    for column in ("temperature_c", "cloud_cover", "radiation_wm2"):
        assert pd.isna(out[column]), column


def test_first_name_wins_even_when_zero():
    assert _features({"temperature_c": 0.0, "temp_c": 9.0})["temperature_c"] == 0.0
