"""Point-in-time QDII premium data used by research and daily signals."""
from pathlib import Path

import numpy as np
import pandas as pd

from market_data import CLOSE_HOUR, MARKET_TZ


DATA_DIR = Path(__file__).parent / "data"
QDII_CODES = {"513100", "513500", "513520", "513130", "513030", "513730", "513880"}
MAX_AGE = 3  # A-share trading sessions since the premium's valuation date
ESTIMATED_LAG = 2  # sessions before an unverified historical NAV can be used in research


def parse_available_at(values):
    timestamps = values.astype("string").str.strip()
    valid = timestamps.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", na=False)
    return pd.to_datetime(timestamps.where(valid), utc=True, format="ISO8601", errors="coerce")


def premium_history(codes, dates, data_dir=DATA_DIR, decision_at=None, *,
                    estimate_history=False):
    """Return decision-time premiums and the most recent observation for display.

    Research uses each session's close. Live can use a known later decision time
    for the final row. Research can approximate the initial availability of
    downloaded history at T+2 close. Explicit publication timestamps and
    later revisions retain their recorded availability.
    """
    index = pd.DatetimeIndex(dates)
    history = pd.DataFrame(index=dates, columns=list(codes), dtype=float)
    if index.empty:
        return history, {}
    closes = (index.tz_localize(MARKET_TZ) + pd.Timedelta(hours=CLOSE_HOUR)).tz_convert("UTC")
    decisions = pd.Series(closes)
    if decision_at is not None:
        decisions.iloc[-1] = pd.Timestamp(decision_at).tz_convert("UTC")
    query = pd.DataFrame({"decision": decisions, "row": np.arange(len(index))})
    latest = {}
    for code in history:
        path = Path(data_dir) / f"{code}_premium.csv"
        if not path.exists():
            continue
        records = pd.read_csv(path)
        if not {"date", "premium", "available_at"} <= set(records):
            continue
        records["date"] = pd.to_datetime(records["date"], errors="coerce")
        records["available_at"] = parse_available_at(records["available_at"])
        records["premium"] = pd.to_numeric(records["premium"], errors="coerce")
        records = records.dropna(subset=["date", "available_at", "premium"])
        records = records[np.isfinite(records["premium"]) & (records["date"] <= index[-1])]
        if records.empty:
            continue
        close_at = (records["date"].dt.tz_localize(MARKET_TZ)
                    + pd.Timedelta(hours=CLOSE_HOUR)).dt.tz_convert("UTC")
        records["available_at"] = records["available_at"].where(
            records["available_at"] >= close_at, close_at)
        records = records.sort_values(["available_at", "date"], kind="stable")
        if estimate_history:
            if "availability_source" in records:
                backfill = records["availability_source"].eq("backfill")
                published = records["date"].loc[records["availability_source"].eq("published")]
                backfill &= ~records["date"].isin(published)
            else:
                # The oldest batch in the previous fetcher schema was the initial import.
                has_source_prices = {"close_raw", "nav"} <= set(records.columns)
                backfill = has_source_prices & records["available_at"].eq(records["available_at"].min())
            first_snapshot = ~records["date"].duplicated() & backfill
            positions = index.searchsorted(records["date"], side="right") + ESTIMATED_LAG - 1
            eligible = first_snapshot & (records["date"] >= index[0]) & (positions < len(index))
            estimated = pd.Series(closes.take(positions[eligible]), index=records.index[eligible])
            earlier = estimated[estimated < records.loc[eligible, "available_at"]]
            records.loc[earlier.index, "available_at"] = earlier
            records = records.sort_values(["available_at", "date"], kind="stable")
        records = records[records["date"] == records["date"].cummax()]
        matched = pd.merge_asof(query.sort_values("decision"), records,
                                left_on="decision", right_on="available_at").sort_values("row")
        age = np.arange(len(index)) + 1 - index.searchsorted(matched["date"], side="right")
        age = np.where(matched["date"] < index[0], np.maximum(age, MAX_AGE + 1), age)
        history[code] = matched["premium"].where(age <= MAX_AGE).to_numpy()
        row = matched.iloc[-1]
        if pd.notna(row["date"]):
            latest[code] = (row["date"].strftime("%Y-%m-%d"), float(row["premium"]), int(age[-1]))
    return history, latest


def premium_blocks(row, limit):
    """A missing/stale QDII observation blocks a new position while enabled."""
    return {code for code, value in row.items()
            if (pd.isna(value) and code in QDII_CODES)
            or (pd.notna(value) and value > limit)}
