# -*- coding: utf-8 -*-
"""从 MiniQMT 导出全历史日线至 data_qmt/（前复权 + 不复权收盘价），供与本地数据核对（含 2021 拆分窗）。

运行: py -3.13 fetch_qmt_data.py   （需先打开 MiniQMT 并登录）
输出: data_qmt/{code}.csv  列: date,open,close,high,low,vol,raw_close
"""
import os

import pandas as pd
from xtquant import xtdata

from market_data import completed_through, market_now, qmt_dates

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data_qmt")
os.makedirs(DATA_DIR, exist_ok=True)

START = "20180101"

ETFS = {
    "512890": "512890.SH",   # 红利低波ETF
    "511260": "511260.SH",   # 十年国债ETF
    "518880": "518880.SH",   # 黄金ETF
}


def fetch(qmt_code: str) -> pd.DataFrame:
    cutoff = completed_through(market_now())
    end = cutoff.replace("-", "")
    xtdata.download_history_data(qmt_code, period="1d", start_time=START, end_time=end)
    df_f = xtdata.get_market_data_ex(
        [], [qmt_code], period="1d", start_time=START, end_time=end,
        dividend_type="front_ratio", fill_data=False,
    )[qmt_code]
    df_r = xtdata.get_market_data_ex(
        [], [qmt_code], period="1d", start_time=START, end_time=end,
        dividend_type="none", fill_data=False,
    )[qmt_code]
    if df_f.empty or df_r.empty:
        raise RuntimeError(f"{qmt_code} 无数据，MiniQMT 是否已登录？")

    dates_f = qmt_dates(df_f.index)
    out = pd.DataFrame({
        "date": dates_f.strftime("%Y-%m-%d"),
        "open": df_f["open"].astype(float).values,
        "close": df_f["close"].astype(float).values,
        "high": df_f["high"].astype(float).values,
        "low": df_f["low"].astype(float).values,
        "vol": df_f["volume"].astype(float).values,
    })
    raw_map = pd.Series(df_r["close"].astype(float).values, index=qmt_dates(df_r.index).strftime("%Y-%m-%d"))
    raw_map = raw_map[~raw_map.index.duplicated(keep="last")]
    out["raw_close"] = out["date"].map(raw_map).astype(float)
    out = out[out["date"] <= cutoff]
    if out.empty:
        raise RuntimeError(f"{qmt_code} 没有已收盘的日线")
    return out.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def main():
    try:
        xtdata.enable_hello = False
    except Exception:
        pass
    print(f"下载区间 {START} ~ {completed_through(market_now())}（MiniQMT 前复权 + 不复权日线）")
    for code, qc in ETFS.items():
        df = fetch(qc)
        df.to_csv(os.path.join(DATA_DIR, f"{code}.csv"), index=False)
        print(f"  {qc}: {df['date'].iloc[0]} ~ {df['date'].iloc[-1]}, {len(df)} 根")
    print(f"完成，输出目录: {DATA_DIR}")


if __name__ == "__main__":
    main()
