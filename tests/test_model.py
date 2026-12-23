import pandas as pd
import pytest

from alerta.model import FEATURES, calendar, features, level


def days(values):
    return pd.DataFrame({
        "date": pd.date_range("2025-08-01", periods=len(values), freq="D").strftime("%Y-%m-%d"),
        "hotspots": values,
        "dry_days": [10] * len(values),
        "rain": [0.0] * len(values),
        "fire_risk": [0.8] * len(values),
        "frp": [5.0] * len(values),
    })


def test_calendar_fills_missing_days_with_zero_hotspots():
    df = days([5, 7, 9]).drop(index=1)
    cal = calendar(df)
    assert cal["hotspots"].tolist() == [5, 0, 9]
    # weather is carried from the day before instead of being lost
    assert cal["dry_days"].tolist() == [10, 10, 10]


def test_calendar_runs_until_the_given_day():
    cal = calendar(days([5, 7]), until=pd.Timestamp("2025-08-05").date())
    assert len(cal) == 5
    assert cal["hotspots"].tolist()[-3:] == [0, 0, 0]


def test_features_do_not_see_the_day_being_predicted():
    base = features(calendar(days([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])))
    changed = features(calendar(days([1, 2, 3, 4, 5, 6, 7, 8, 9, 999])))
    # row 8 predicts day 9 (the 10th value): only its target may change
    assert base.loc[8, FEATURES].tolist() == changed.loc[8, FEATURES].tolist()
    assert base.loc[8, "target"] == 10
    assert changed.loc[8, "target"] == 999


def test_lags_and_windows():
    f = features(calendar(days([1, 2, 3, 4, 5, 6, 7, 8])))
    row = f.iloc[7]
    assert row["hotspots"] == 8
    assert row["lag_1"] == 7
    assert row["lag_2"] == 6
    assert row["sum_7"] == sum([2, 3, 4, 5, 6, 7, 8])
    assert row["max_7"] == 8


def test_season_is_the_season_of_tomorrow():
    f = features(calendar(pd.DataFrame({
        "date": ["2025-06-30"], "hotspots": [1], "dry_days": [0], "rain": [0], "fire_risk": [0], "frp": [0],
    })))
    assert f.iloc[0]["dry_season"] == 1  # tomorrow is July 1st


@pytest.mark.parametrize("value,expected", [(0, "low"), (50, "moderate"), (300, "high"), (2000, "extreme")])
def test_level(value, expected):
    assert level(value, {"moderate": 40, "high": 200, "extreme": 1000}) == expected
