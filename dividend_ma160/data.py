"""数据层：baostock 不复权日K + 公告精确拆分/分红复权 + 本地 CSV 缓存。

设计要点：
1. 为什么不用腾讯减法前复权：高派息 ETF（如 511260 / 510880）在减法前复权下会扭曲比例收益。
2. 为什么不能盲信 baostock 的 preclose 处理停牌拆分：512890 于 2021-10-22 停牌做 1:2 拆分，
   10-25 复牌 preclose 被重置为 0.801（与当日收盘相同），用 close/preclose 会吞掉停牌期 -2.26% 真实变动。
3. 本模块基于不复权日线 + 显式公告拆分表 KNOWN_SPLITS + 除息日 prev_close - preclose 提取现金分红，
   同时对未登记的大幅除权/折算（>20%）自动抛错守护，并保留精确公告分红发放日 KNOWN_DIV_PAY_DATES。
"""
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from market_data import MARKET_TZ, completed_through, market_now

DATA_DIR = Path(__file__).parent / "data"

# 标的池：6位代码 -> (baostock代码, 名称)
ETF_POOL = {
    "512890": ("sh.512890", "红利低波ETF"),
    "511260": ("sh.511260", "十年国债ETF"),
    "518880": ("sh.518880", "黄金ETF"),
}

DEFAULT_CODES = ["512890", "511260", "518880"]

# 已知份额拆分公告表：{6位代码: [(除权拆分日, 拆分倍数)]}
KNOWN_SPLITS = {
    "512890": [("2021-10-25", 2.0)],
}

# 已知现金分红精确发放日映射表（依据基金公告）：{(6位代码, 除息日): 发放日}
# 未登记的新分红兜底按 DIV_SETTLE_DAYS (T+1 交易日) 结转可用现金
KNOWN_DIV_PAY_DATES = {
    ("511260", "2025-09-23"): "2025-09-24",
    ("511260", "2025-12-26"): "2025-12-29",
    ("511260", "2026-03-25"): "2026-03-30",  # 该次公告实际为 T+3 交易日发放
    ("511260", "2026-06-25"): "2026-06-26",
    ("511260", "2026-09-18"): "2026-09-21",
    ("511260", "2026-12-22"): "2026-12-23",
}

_START = "2018-01-01"


def build_corporate_actions_and_adj(code: str, df: pd.DataFrame) -> pd.DataFrame:
    """根据原始不复权日线 + KNOWN_SPLITS 构造 split_ratio, div_cash 与等比前复权 adj_open/adj_close。"""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)
    n = len(out)
    split_map = {pd.Timestamp(d): float(r) for d, r in KNOWN_SPLITS.get(code, [])}

    split_arr = np.ones(n, dtype=float)
    div_arr = np.zeros(n, dtype=float)

    for i in range(1, n):
        dt = out.loc[i, "date"]
        prev_c = float(out.loc[i - 1, "close"])
        pre_c = float(out.loc[i, "preclose"])
        if dt in split_map:
            split_arr[i] = split_map[dt]
            continue
        if pre_c > 0 and prev_c > 0:
            ratio = pre_c / prev_c
            if abs(ratio - 1.0) > 0.20:
                raise ValueError(
                    f"[{code}] {dt.strftime('%Y-%m-%d')} 检测到未登记的大幅除权/折算 "
                    f"(prev_close={prev_c}, preclose={pre_c}, ratio={ratio:.4f})，"
                    f"请核对基金公告并在 data.KNOWN_SPLITS 中登记！"
                )
            d_cash = prev_c - pre_c
            if d_cash > max(0.005, prev_c * 0.002):
                div_arr[i] = d_cash

    qfq_factor = np.ones(n, dtype=float)
    running = 1.0
    for i in range(n - 1, 0, -1):
        if split_arr[i] != 1.0:
            running /= split_arr[i]
        elif div_arr[i] > 0.0:
            prev_c = float(out.loc[i - 1, "close"])
            running *= (prev_c - div_arr[i]) / prev_c
        qfq_factor[i - 1] = running

    out["split_ratio"] = split_arr
    out["div_cash"] = div_arr
    out["adj_close"] = out["close"].values * qfq_factor
    out["adj_open"] = out["open"].values * qfq_factor
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out


def _fetch_remote_batch(codes: list, cutoff: str) -> dict:
    import time
    import baostock as bs

    end_date = (pd.Timestamp(cutoff) + timedelta(days=1)).strftime("%Y-%m-%d")
    lg = None
    for attempt in range(3):
        lg = bs.login()
        if lg.error_code == "0":
            break
        time.sleep(1.0 * (attempt + 1))
    if lg is None or lg.error_code != "0":
        raise RuntimeError(f"baostock 登录失败: {getattr(lg, 'error_msg', '未知错误')}")

    fetched = {}
    try:
        for code in codes:
            bs_code = ETF_POOL[code][0]
            rs = bs.query_history_k_data_plus(
                bs_code,
                "date,open,high,low,close,preclose,volume,tradestatus",
                start_date=_START,
                end_date=end_date,
                frequency="d",
                adjustflag="3",
            )
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if not rows:
                raise RuntimeError(f"{code} 未获取到历史日线数据")
            df = pd.DataFrame(rows, columns=rs.fields)
            for c in ["open", "high", "low", "close", "preclose", "volume"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df[(df["tradestatus"] == "1") & (df["close"] > 0) & (df["open"] > 0)]
            df = df[df["date"] <= cutoff].drop_duplicates("date").sort_values("date")
            if df.empty:
                raise RuntimeError(f"{code} 没有已收盘的日线数据")
            cols = ["date", "open", "high", "low", "close", "preclose", "volume"]
            fetched[code] = build_corporate_actions_and_adj(code, df[cols])
    finally:
        bs.logout()
    return fetched


def load_panel(codes: list = None, refresh: bool = False, data_dir: Path = DATA_DIR) -> dict:
    """加载标的池日K，返回 {code: DataFrame}（索引为 'YYYY-MM-DD' 字符串，含 raw 与 adj 列）。"""
    codes = list(codes or DEFAULT_CODES)
    data_dir = Path(data_dir)
    data_dir.mkdir(exist_ok=True)
    now = market_now()
    cutoff = completed_through(now)

    need_fetch = []
    cached = {}
    for code in codes:
        cache = data_dir / f"{code}.csv"
        if cache.exists() and not refresh:
            df = pd.read_csv(cache, dtype={"date": str})
            saved = pd.Timestamp(cache.stat().st_mtime, unit="s", tz="UTC").tz_convert(MARKET_TZ)
            # 若文件在收盘前写入，丢掉其中的盘中未收盘 K 线
            df = df[df["date"] <= min(cutoff, completed_through(saved))]
            if completed_through(saved) == cutoff and not df.empty:
                if cutoff < now.strftime("%Y-%m-%d") or df["date"].max() == cutoff:
                    raw_cols = [c for c in ["date", "open", "high", "low", "close", "preclose", "volume"] if c in df.columns]
                    cached[code] = build_corporate_actions_and_adj(code, df[raw_cols])
                    continue
        need_fetch.append(code)

    if need_fetch:
        try:
            fetched = _fetch_remote_batch(need_fetch, cutoff)
            for code, df in fetched.items():
                df.to_csv(data_dir / f"{code}.csv", index=False)
                cached[code] = df
        except Exception as exc:
            # baostock 盘后偶发维护时，若本地存在历史缓存则安全降级并醒目告警
            missing_hard = [c for c in need_fetch if not (data_dir / f"{c}.csv").exists()]
            if missing_hard:
                raise
            print(f"⚠️ 远程拉取失败（{exc}），暂沿用本地已有缓存（请稍后 --refresh 更新）")
            for code in need_fetch:
                cache = data_dir / f"{code}.csv"
                df = pd.read_csv(cache, dtype={"date": str})
                saved = pd.Timestamp(cache.stat().st_mtime, unit="s", tz="UTC").tz_convert(MARKET_TZ)
                # 回退旧缓存时同样必须严格剔除可能存在的盘中未收盘 K 线
                df = df[df["date"] <= min(cutoff, completed_through(saved))]
                if df.empty:
                    raise RuntimeError(f"{code} 本地缓存过滤未收盘数据后为空")
                raw_cols = [c for c in ["date", "open", "high", "low", "close", "preclose", "volume"] if c in df.columns]
                cached[code] = build_corporate_actions_and_adj(code, df[raw_cols])

    panel = {}
    for code in codes:
        df = cached[code]
        panel[code] = df.set_index("date")
        print(f"  {ETF_POOL.get(code, (code, code))[1]}({code}): "
              f"{df['date'].iloc[0]} ~ {df['date'].iloc[-1]}, {len(df)} 根")
    return panel
