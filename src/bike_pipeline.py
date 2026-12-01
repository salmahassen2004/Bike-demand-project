"""
bike_pipeline.py
================
Reusable functions for the Oslo City Bike hourly demand project.

The notebooks in notebooks/ import from this module so that the same
logic is used for data preparation, modelling and the GenAI agent.

Pipeline:  raw monthly CSVs -> cleaned trips -> hourly demand table
           -> calendar / lag / weather features -> models -> evaluation
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
EXTERNAL_DIR = PROJECT_DIR / "data" / "external"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
WEATHER_FILE = EXTERNAL_DIR / "weather_oslo_hourly.csv"

LOCAL_TZ = "Europe/Oslo"

# Train / test split (chronological, never shuffled)
TRAIN_END = "2026-06-30"   # last date used for training
TEST_START = "2026-07-01"  # first date used for testing


# ---------------------------------------------------------------------------
# Norwegian public holidays (computed, so the agent also works for future years)
# ---------------------------------------------------------------------------
def easter_sunday(year: int) -> pd.Timestamp:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year=year, month=month, day=day)


def norwegian_holidays(year: int) -> list:
    e = easter_sunday(year)
    fixed = [f"{year}-01-01", f"{year}-05-01", f"{year}-05-17", f"{year}-12-25", f"{year}-12-26"]
    movable = [e + pd.Timedelta(days=x) for x in (-7, -3, -2, 0, 1, 39, 49, 50)]
    # palmesøndag, skjærtorsdag, langfredag, påskedag, 2. påskedag,
    # Kristi himmelfart, pinsedag, 2. pinsedag
    return sorted(pd.to_datetime(fixed).date.tolist() + [d.date() for d in movable])


PUBLIC_HOLIDAYS = [d for y in range(2024, 2031) for d in norwegian_holidays(y)]

# Days that are not official holidays but behave like them (Christmas week, 24 Dec – 1 Jan)
CHRISTMAS_PERIOD = [d.date() for y in range(2024, 2031)
                    for d in pd.date_range(f"{y}-12-24", f"{y + 1}-01-01")]



# ---------------------------------------------------------------------------
# 1. Loading and cleaning
# ---------------------------------------------------------------------------
def load_raw_trips(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Read and combine all monthly trip CSV files in data/raw/."""
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir}. Download the monthly files from "
            "https://oslobysykkel.no/apne-data/historisk (see README)."
        )
    frames = []
    for f in files:
        df = pd.read_csv(f)
        df["source_file"] = f.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def parse_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Parse start/end timestamps and convert UTC -> Europe/Oslo.

    The raw files mix two formats: most timestamps have fractional seconds
    ("2026-07-31 22:00:00.651000+00:00") but some do not
    ("2026-07-01 00:28:40+00:00"). With default parsing pandas infers the
    format from the first row and silently turns the other format into NaT.
    format="ISO8601" parses both correctly.
    """
    df = df.copy()
    for col in ["started_at", "ended_at"]:
        df[col] = pd.to_datetime(df[col], format="ISO8601", utc=True).dt.tz_convert(LOCAL_TZ)
    return df


def clean_trips(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove records that are unlikely to be real trips.

    Returns the cleaned frame and a report of how many rows each rule removed.
    Rules:
      1. exact duplicates
      2. duration < 60 s  (false starts / docking errors)
      3. same start and end station AND duration < 120 s
         (bike taken out and returned immediately, typically a faulty bike)
    Long trips are kept: the target is the number of trip *starts*, so a long
    duration does not make the start less real.
    """
    report = {"rows_in": len(df)}

    n = len(df)
    df = df.drop_duplicates()
    report["removed_duplicates"] = n - len(df)

    n = len(df)
    df = df[df["duration"] >= 60]
    report["removed_duration_under_60s"] = n - len(df)

    n = len(df)
    same_station_quick = (df["start_station_id"] == df["end_station_id"]) & (df["duration"] < 120)
    df = df[~same_station_quick]
    report["removed_same_station_under_120s"] = n - len(df)

    report["kept_long_trips_over_3h"] = int((df["duration"] > 3 * 3600).sum())
    report["rows_out"] = len(df)
    return df.reset_index(drop=True), report



# ---------------------------------------------------------------------------
# 2. Aggregation
# ---------------------------------------------------------------------------
def build_hourly_demand(trips: pd.DataFrame) -> pd.DataFrame:
    """Count trip starts per local date and hour, including zero-trip hours."""
    t = trips["started_at"]
    counts = (
        pd.DataFrame({"date": t.dt.date, "hour": t.dt.hour})
        .groupby(["date", "hour"]).size().rename("trip_count")
    )
    all_dates = pd.date_range(t.min().date(), t.max().date(), freq="D").date
    full_index = pd.MultiIndex.from_product([all_dates, range(24)], names=["date", "hour"])
    hourly = counts.reindex(full_index, fill_value=0).reset_index()
    hourly["date"] = pd.to_datetime(hourly["date"])
    hourly["timestamp"] = hourly["date"] + pd.to_timedelta(hourly["hour"], unit="h")
    return hourly[["timestamp", "date", "hour", "trip_count"]]



def flag_anomalies(hourly: pd.DataFrame, k: float = 4.0, min_count: int = 150) -> pd.DataFrame:
    """Flag isolated extreme hours (e.g. 1 957 trip starts at 02:00 on a Sunday).

    An hour is flagged when its count is above Q3 + k*IQR of comparable hours
    (same calendar month, same hour of day, same workday/weekend type) AND above
    an absolute floor (min_count), so quiet winter hours are not flagged for
    small fluctuations. Flagged hours get trip_count_clean = the median of the
    comparable hours. The original count is kept in trip_count.
    """
    df = hourly.copy()
    grp_keys = [df["date"].dt.to_period("M"), df["hour"], (df["date"].dt.dayofweek < 5)]
    g = df.groupby(grp_keys)["trip_count"]
    q1, q3 = g.transform(lambda s: s.quantile(0.25)), g.transform(lambda s: s.quantile(0.75))
    median = g.transform("median")
    df["is_anomaly"] = ((df["trip_count"] > q3 + k * (q3 - q1)) & (df["trip_count"] > min_count)).astype(int)
    df["trip_count_clean"] = np.where(df["is_anomaly"] == 1, median.round(), df["trip_count"]).astype(int)
    return df



def build_station_profile(trips: pd.DataFrame) -> pd.DataFrame:
    """Average starts and ends per station, day type and hour.

    net_flow = avg_ends - avg_starts.  A negative value means the station
    loses bikes in that hour (it risks running empty); a positive value
    means it fills up (it risks running out of free docks).
    Used by the GenAI agent for rebalancing recommendations.
    """
    def day_type(ts):
        d = ts.dt.date
        weekend = ts.dt.dayofweek >= 5
        holiday = pd.Series(d).isin(set(PUBLIC_HOLIDAYS)).values
        return np.where(weekend | holiday, "weekend/holiday", "workday")

    starts = pd.DataFrame({
        "station": trips["start_station_name"],
        "date": trips["started_at"].dt.date,
        "hour": trips["started_at"].dt.hour,
        "day_type": day_type(trips["started_at"]),
    })
    ends = pd.DataFrame({
        "station": trips["end_station_name"],
        "date": trips["ended_at"].dt.date,
        "hour": trips["ended_at"].dt.hour,
        "day_type": day_type(trips["ended_at"]),
    })
    # number of days of each type, to turn totals into averages per day
    all_days = pd.Series(pd.date_range(trips["started_at"].min().date(),
                                       trips["started_at"].max().date()))
    days_of_type = pd.Series(day_type(all_days)).value_counts()

    s = starts.groupby(["station", "day_type", "hour"]).size().rename("starts")
    e = ends.groupby(["station", "day_type", "hour"]).size().rename("ends")
    prof = pd.concat([s, e], axis=1).fillna(0).reset_index()
    prof["n_days"] = prof["day_type"].map(days_of_type)
    prof["avg_starts"] = prof["starts"] / prof["n_days"]
    prof["avg_ends"] = prof["ends"] / prof["n_days"]
    prof["net_flow"] = prof["avg_ends"] - prof["avg_starts"]
    return prof[["station", "day_type", "hour", "avg_starts", "avg_ends", "net_flow"]].round(3)


# ---------------------------------------------------------------------------
# 3. Features
# ---------------------------------------------------------------------------
TARGET = "trip_count_clean"   # hourly trip starts with flagged anomalies replaced
CALENDAR_FEATURES = ["hour", "dayofweek", "month", "is_weekend", "is_holiday",
                     "is_christmas_period", "is_workday"]
LAG_FEATURES = ["lag_24h", "lag_168h", "mean_prev_day", "mean_same_hour_prev_week"]
WEATHER_FEATURES = ["temperature", "precipitation", "wind_speed"]


def add_calendar_features(hourly: pd.DataFrame) -> pd.DataFrame:
    df = hourly.copy()
    d = df["date"].dt.date
    df["dayofweek"] = df["date"].dt.dayofweek        # 0 = Monday
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_holiday"] = d.isin(set(PUBLIC_HOLIDAYS)).astype(int)
    df["is_christmas_period"] = d.isin(set(CHRISTMAS_PERIOD)).astype(int)
    df["is_workday"] = ((df["is_weekend"] == 0) & (df["is_holiday"] == 0)
                        & (df["is_christmas_period"] == 0)).astype(int)
    return df



def add_lag_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Lag features that are known at midnight before the day being predicted
    (a *day-ahead* forecast). No feature uses information from the same day,
    so there is no leakage from the target.
    """
    df = hourly.sort_values("timestamp").copy()
    y = df[TARGET]
    df["lag_24h"] = y.shift(24)                       # same hour yesterday
    df["lag_168h"] = y.shift(168)                     # same hour last week
    # mean of all 24 hours of the previous day
    daily_mean = df.groupby("date")[TARGET].transform("mean")
    df["mean_prev_day"] = daily_mean.shift(24)
    # mean of the same hour over the previous 7 days
    df["mean_same_hour_prev_week"] = (
        df.groupby("hour")[TARGET]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=7).mean())
    )
    return df



def load_weather(path: Path = WEATHER_FILE) -> pd.DataFrame | None:
    """Load hourly weather downloaded by src/download_weather.py, if present."""
    path = Path(path)
    if not path.exists():
        return None
    w = pd.read_csv(path)
    w["time"] = pd.to_datetime(w["time"], utc=True).dt.tz_convert(LOCAL_TZ)
    w["date"] = pd.to_datetime(w["time"].dt.date)
    w["hour"] = w["time"].dt.hour
    # DST: the autumn change gives two "02" hours -> average them
    w = (w.groupby(["date", "hour"])[WEATHER_FEATURES].mean().reset_index())
    return w


def build_feature_table(hourly: pd.DataFrame, weather: pd.DataFrame | None = None) -> pd.DataFrame:
    if "trip_count_clean" not in hourly.columns:
        hourly = flag_anomalies(hourly)
    df = add_calendar_features(hourly)
    df = add_lag_features(df)
    if weather is not None:
        df = df.merge(weather, on=["date", "hour"], how="left")
        # a few missing hours (DST spring-forward) -> interpolate
        df[WEATHER_FEATURES] = df[WEATHER_FEATURES].interpolate(limit_direction="both")
    return df


def train_test_split_time(df: pd.DataFrame):
    train = df[df["date"] <= TRAIN_END]
    test = df[df["date"] >= TEST_START]
    return train, test



# ---------------------------------------------------------------------------
# 4. Evaluation helpers
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


DEMAND_LEVELS = ["Low", "Normal", "Peak"]


def demand_level(values, low_threshold: float, peak_threshold: float) -> np.ndarray:
    """Turn hourly trip counts into operational demand levels."""
    v = np.asarray(values)
    return np.where(v < low_threshold, "Low", np.where(v >= peak_threshold, "Peak", "Normal"))
