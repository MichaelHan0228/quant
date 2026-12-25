"""Trading-session dates and market helpers shared by data, backtest, and QMT signal."""
import json
from datetime import time
from functools import lru_cache
from urllib.request import Request, urlopen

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
    url = (
        "https://www.szse.cn/api/report/exchange/onepersistenthour/monthList"
        f"?month={month}"
    )
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=4) as response:
        rows = json.load(response)["data"]
    days = {pd.Timestamp(row["jyrq"]): str(row["jybz"]) for row in rows}
    first = pd.Timestamp(month)
    if (set(days) != set(pd.date_range(first, periods=first.days_in_month))
            or not set(days.values()) <= {"0", "1"}):
        raise ValueError(f"交易日历缺少 {month} 的完整数据")
    return {date for date, flag in days.items() if flag == "1"}


def signal_session_issue(last_dates, now, *, signal_date=None, state_date=None):
    """Return why the latest aligned close cannot be used as an actionable next-open order."""
    days = {pd.Timestamp(date) for date in last_dates}
    if len(days) != 1:
        return "各标的最新收盘日期未对齐"
    day = days.pop()
    if state_date and day < pd.Timestamp(state_date):
        return "行情早于已保存状态"
    if signal_date is not None and day != pd.Timestamp(signal_date):
        return "最新收盘日的均线信号数据不完整"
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
        sessions = set(pd.bdate_range(start, today))
    if today in sessions and OPEN_TIME <= now.time() < time(CLOSE_HOUR):
        return "交易时段已开始，上一收盘信号仅供查看"
    last_completed = max((s for s in sessions if s <= cutoff), default=None)
    if last_completed is not None and day != last_completed:
        return f"行情截至 {day.date()}，最新应收盘交易日为 {last_completed.date()}"
    return None


def qmt_dates(index):
    labels = index.astype(str)
    try:
        return pd.to_datetime(labels, format="%Y%m%d")
    except ValueError:
        return (
            pd.to_datetime(labels.astype("int64"), unit="ms", utc=True)
            .tz_convert(MARKET_TZ)
            .tz_localize(None)
            .normalize()
        )
