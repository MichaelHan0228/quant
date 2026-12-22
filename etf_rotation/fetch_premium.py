"""拉取 QDII ETF 溢价率历史：腾讯不复权收盘价 / 天天基金单位净值 - 1。

天天基金历史接口提供净值归属日。记录采集时刻作为最早可验证的可用时间，
重复刷新保留已验证的时间戳。

用法: python fetch_premium.py [代码...]   （默认 513100）
输出: data/{code}_premium.csv  (date, close_raw, nav, premium, available_at, availability_source)
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from market_data import MARKET_TZ, completed_through, market_now
from premium_data import DATA_DIR, parse_available_at



def _get(url: str, encoding: str = "utf-8") -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0",
                                               "Referer": "https://fund.eastmoney.com/"})
    for attempt in range(3):
        try:
            return urllib.request.urlopen(req, timeout=15).read().decode(
                encoding, errors="ignore")
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))


def _raw_kline(tencent_code: str, start: str = "2013-01-01") -> pd.DataFrame:
    """腾讯不复权日K（溢价必须用不复权价对净值）。"""
    cutoff = completed_through(market_now())
    end = cutoff
    rows = []
    while True:
        url = ("https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?"
               f"param={tencent_code},day,{start},{end},640,")
        node = json.loads(_get(url))["data"][tencent_code]
        chunk = node.get("day") or []
        if not chunk:
            break
        rows = chunk + rows
        if len(chunk) < 640 or chunk[0][0] <= start:
            break
        end = (pd.Timestamp(chunk[0][0]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        time.sleep(0.3)
    df = pd.DataFrame([(r[0], r[2]) for r in rows if r[0] <= cutoff],
                      columns=["date", "close_raw"])
    return df.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)


def _unit_nav(code: str) -> pd.DataFrame:
    """天天基金单位净值历史（pingzhongdata）。"""
    raw = _get(f"https://fund.eastmoney.com/pingzhongdata/{code}.js")
    m = re.search(r"Data_netWorthTrend\s*=\s*(\[.*?\])\s*;", raw, re.S)
    if not m:
        raise RuntimeError(f"{code} 净值数据解析失败")
    rows = json.loads(m.group(1))
    df = pd.DataFrame({"date": [pd.Timestamp(r["x"], unit="ms", tz="UTC")
                                .tz_convert(MARKET_TZ).strftime("%Y-%m-%d")
                                for r in rows],
                       "nav": [float(r["y"]) for r in rows]})
    return df.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)


def fetch_premium(code: str) -> pd.DataFrame:
    prefix = "sh" if code.startswith(("5", "6")) else "sz"
    px = _raw_kline(f"{prefix}{code}")
    nav = _unit_nav(code)
    df = px.merge(nav, on="date", how="inner")
    df["close_raw"] = df["close_raw"].astype(float)
    df = df.loc[(df["close_raw"] > 0) & (df["nav"] > 0)].sort_values("date")
    if df.empty:
        raise RuntimeError(f"{code} 未找到同日的收盘价及净值")
    df["premium"] = df["close_raw"] / df["nav"] - 1
    df["available_at"] = market_now().isoformat()
    df["availability_source"] = "backfill"
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"{code}_premium.csv"
    columns = ["date", "close_raw", "nav", "premium", "available_at"]
    if path.exists():
        old = pd.read_csv(path, dtype={"date": str}, float_precision="round_trip")
        if {"date", "premium", "available_at"} <= set(old):
            # 保留旧快照，历史修订只从新版本被观测到的时点起生效。
            seen_at = parse_available_at(old["available_at"])
            current = old.assign(seen_at=seen_at).dropna(subset=["seen_at"])
            current = current.sort_values("seen_at").drop_duplicates("date", keep="last").set_index("date")
            aligned = current.reindex(index=df["date"], columns=["close_raw", "nav"])
            unchanged = ((df["close_raw"].to_numpy() == aligned["close_raw"].to_numpy()) &
                         (df["nav"].to_numpy() == aligned["nav"].to_numpy()))
            df = df.loc[~unchanged]
            if "availability_source" not in old:
                if {"close_raw", "nav"} <= set(old):
                    old["availability_source"] = "observed"
                    old.loc[seen_at.eq(seen_at.min()), "availability_source"] = "backfill"
                else:
                    old["availability_source"] = "published"
            df = df.assign(availability_source="observed")
            df = pd.concat([old, df], ignore_index=True)
    columns.append("availability_source")
    out = df[columns].sort_values(["date", "available_at"])
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as tmp:
        temp_path = Path(tmp.name)
    try:
        out.to_csv(temp_path, index=False)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"{code}: {out['date'].iloc[0]} ~ {out['date'].iloc[-1]}, {len(out)} 天, "
          f"溢价率 min={out['premium'].min():.2%} max={out['premium'].max():.2%} "
          f"均值={out['premium'].mean():.2%}, >3%天数={(out['premium'] > 0.03).sum()}")
    print(f"  已保存: {path}")
    return out


if __name__ == "__main__":
    for code in (sys.argv[1:] or ["513100"]):
        fetch_premium(code)
