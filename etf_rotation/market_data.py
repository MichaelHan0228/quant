"""Trading-session dates and prices shared by the feed and strategy engines."""
import json
from datetime import time
from functools import lru_cache
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


MARKET_TZ = "Asia/Shanghai"
CLOSE_HOUR = 15
OPEN_TIME = time(9, 30)


def market_now():
    return pd.Timestamp.now(tz=MARKET_TZ)


def completed_through(now):
    day = now.normalize()
    if now.hour < CLOSE_HOUR:
        day -= pd.Timedelta(days=1)
    return day.strftime("%Y-%m-%d")


@lru_cache(maxsize=4)
def _exchange_month(month):
    url = ("https://www.szse.cn/api/report/exchange/onepersistenthour/monthList"
           f"?month={month}")
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=4) as response:
        rows = json.load(response)["data"]
    days = {pd.Timestamp(row["jyrq"]): str(row["jybz"]) for row in rows}
    first = pd.Timestamp(month)
    if (set(days) != set(pd.date_range(first, periods=first.days_in_month))
            or not set(days.values()) <= {"0", "1"}):
        raise ValueError(f"交易日历缺少 {month} 的完整数据")
    return {date for date, flag in days.items() if flag == "1"}


def signal_session_issue(last_dates, now, *, score_date=None, state_date=None):
    """Return why the latest aligned close cannot be used for the next open."""
    days = {pd.Timestamp(date) for date in last_dates}
    if len(days) != 1:
        return "各标的最新收盘日期未对齐"
    day = days.pop()
    if state_date and day < pd.Timestamp(state_date):
        return "行情早于已保存状态"
    if score_date is not None and day != pd.Timestamp(score_date):
        return "最新收盘日的因子数据不完整"
    today = pd.Timestamp(now.date())
    cutoff = pd.Timestamp(completed_through(now))
    if day > cutoff:
        return "最新日线尚未收盘"
    if day == today:
        return None

    start = today - pd.Timedelta(days=14)
    try:
        months = pd.period_range(start, today, freq="M")
        sessions = set().union(*(_exchange_month(str(month)) for month in months))
    except (OSError, ValueError, KeyError, TypeError):
        # Weekdays preserve ordinary pre-open and weekend operation offline.
        sessions = set(pd.bdate_range(start, today))
    if today in sessions and OPEN_TIME <= now.time() < time(CLOSE_HOUR):
        return "交易时段已开始，上一收盘信号仅供查看"
    last_completed = max((session for session in sessions if session <= cutoff), default=None)
    if last_completed is not None and day != last_completed:
        return f"行情截至 {day.date()}，最新应收盘交易日为 {last_completed.date()}"
    return None


def read_daily_csv(path):
    """Exclude the incomplete session in a CSV captured before the close."""
    captured = pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").tz_convert(MARKET_TZ)
    cutoff = min(completed_through(captured), completed_through(market_now()))
    frame = pd.read_csv(path, dtype={"date": str})
    return frame.loc[frame["date"] <= cutoff]


def qmt_dates(index):
    labels = index.astype(str)
    try:
        return pd.to_datetime(labels, format="%Y%m%d")
    except ValueError:
        return (pd.to_datetime(labels.astype("int64"), unit="ms", utc=True)
                .tz_convert(MARKET_TZ).tz_localize(None).normalize())


def session_prices(panel, dates):
    """Return executable opens plus opening and closing marks for positions."""
    raw_opens, raw_closes = {}, {}
    for code, frame in panel.items():
        opening, closing = frame["open"], frame["close"]
        volume = frame.get("volume", frame.get("vol"))
        if volume is not None:
            no_trade = volume.notna() & (volume <= 0)
            opening, closing = opening.mask(no_trade), closing.mask(no_trade)
        raw_opens[code] = opening.where(np.isfinite(opening) & (opening > 0))
        raw_closes[code] = closing.where(np.isfinite(closing) & (closing > 0))
    executable = pd.DataFrame(raw_opens).reindex(dates)
    closes = pd.DataFrame(raw_closes).reindex(dates).combine_first(executable).ffill()
    opens = executable.combine_first(closes.shift())
    return executable, opens, closes


def portfolio_vol_exposure(rets, target_weights, vol_target, vol_target_n, end_idx=None):
    """Estimate unscaled full-exposure portfolio volatility and quantized exposure.

    Uses the trailing `vol_target_n` daily returns of the normalized target basket
    (100% full exposure), avoiding the deleveraging feedback loop of scaled-NAV vol.
    Returns (exposure, realized_vol) where exposure is quantized in 0.25 steps.
    """
    if vol_target <= 0 or not target_weights:
        return 1.0, None
    pos = len(rets) - 1 if end_idx is None else int(end_idx)
    if pos < vol_target_n:
        return 1.0, None
    cols = [c for c in target_weights if c in rets.columns]
    if not cols:
        return 1.0, None
    w = np.array([float(target_weights[c]) for c in cols], dtype=float)
    w_sum = w.sum()
    if w_sum <= 0:
        return 1.0, None
    w = w / w_sum
    sub = rets[cols].iloc[pos - vol_target_n + 1:pos + 1].dropna()
    if len(sub) < max(10, vol_target_n // 2):
        return 1.0, None
    port_r = (sub.to_numpy() * w).sum(axis=1)
    realized = float(pd.Series(port_r).std()) * np.sqrt(252)
    ex = min(1.0, vol_target / realized) if realized > 0 else 1.0
    return round(ex * 4) / 4.0, realized
