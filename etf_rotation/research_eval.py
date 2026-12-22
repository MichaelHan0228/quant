# -*- coding: utf-8 -*-
"""可一键复跑的策略研究与核对脚本（基于当前默认配置 25%/40日 满仓组合波动率目标）。

覆盖 4 组对照：
  1. 当前默认配置基线（REAL 2020起 / REAL 2014起 / PROXY_10Y 2014起）+ 开启 3% QDII 溢价过滤基线
  2. REAL 2014起 vs PROXY_10Y 2014起 在 OOS (2022起) 的逐日收益与持仓误差核对
  3. 因子消融（去乖离/斜率/效率及单因子）、资产消融（逐只移除 ETF）与简单基准（6资产等权、简单涨幅动量）
  4. 基于日线 OHLC 的成交价扰动压力测试（按买卖方向涨跌停检查、滑点梯度、VWAP 近似、不利追价 α=0.15、Top2 vs Top1）

用法：
  python research_eval.py --end 2026-12-18
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))

from backtest import run_backtest
from data import DATA_DIR, _fetch_chunk, load_kline
from factors import Params
from market_data import portfolio_vol_exposure, read_daily_csv, session_prices
from run import _params_from, _parse_args

CORE6 = ["512890", "159949", "513100", "518880", "159985", "511260"]
NAMES = {
    "512890": "红利低波", "159949": "创业板50", "513100": "纳指",
    "518880": "黄金", "159985": "豆粕", "511260": "十年国债",
}
PROXY_TENCENT = {
    "511010": "sh511010",  # 国债ETF (2013-03) -> 拼接 511260 上市前
    "510880": "sh510880",  # 红利ETF (2007-01) -> 拼接 512890 上市前
    "159915": "sz159915",  # 创业板ETF (2011-12) -> 拼接 159949 上市前
}


def _load_or_fetch_proxy(code: str, end_date: str) -> pd.DataFrame:
    """加载代理 ETF 日线（优先读 data/{code}.csv，缺失或早于 end_date 时从腾讯补拉）。"""
    path = DATA_DIR / f"{code}.csv"
    if path.exists():
        df = read_daily_csv(path)
        if not df.empty and df["date"].max() >= end_date:
            return df.loc[df["date"] <= end_date].set_index("date").astype(float)
    tc = PROXY_TENCENT[code]
    start, cur_end, rows = "2012-01-01", end_date, []
    while True:
        chunk = _fetch_chunk(tc, start, cur_end)
        if not chunk:
            break
        rows = chunk + rows
        if len(chunk) < 640 or chunk[0][0] <= start:
            break
        cur_end = (pd.Timestamp(chunk[0][0]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
    df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    for col in ("open", "close", "high", "low", "volume"):
        df[col] = df[col].astype(float)
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    return df.loc[df["date"] <= end_date].set_index("date")


def splice_before_listing(target_df: pd.DataFrame, proxy_df: pd.DataFrame) -> pd.DataFrame:
    """用相近代理 ETF 向前拼接目标 ETF 上市前空白期，不改上市后真实 K 线。"""
    first_dt = target_df.index[0]
    p = proxy_df.loc[:first_dt]
    if len(p) <= 1:
        return target_df.copy()
    ratio = (target_df.at[first_dt, "close"] / p.at[first_dt, "close"]
             if first_dt in p.index else target_df.at[first_dt, "open"] / p["close"].iloc[-1])
    pre = p.loc[p.index < first_dt].copy()
    for col in ("open", "close", "high", "low"):
        pre[col] = pre[col] * ratio
    return pd.concat([pre, target_df]).sort_index()


def load_panels(end_date: str):
    real = {}
    for c in CORE6:
        path = DATA_DIR / f"{c}.csv"
        df = read_daily_csv(path) if path.exists() else load_kline(c)
        if df.empty or df["date"].max() < end_date:
            df = load_kline(c, refresh=True)
        real[c] = df.loc[df["date"] <= end_date].set_index("date").astype(float)

    p511010 = _load_or_fetch_proxy("511010", end_date)
    p510880 = _load_or_fetch_proxy("510880", end_date)
    p159915 = _load_or_fetch_proxy("159915", end_date)
    proxy = {
        "512890": splice_before_listing(real["512890"], p510880),
        "159949": splice_before_listing(real["159949"], p159915),
        "513100": real["513100"],
        "518880": real["518880"],
        "159985": real["159985"],
        "511260": splice_before_listing(real["511260"], p511010),
    }
    return real, proxy


def fast_factor_matrices(panel: dict, window: int = 25):
    """纯 NumPy 因子矩阵（与 factors.factor_matrices 精度等价到 1e-15）。"""
    dates = pd.Index(sorted({d for df in panel.values() for d in df.index}))
    x0 = np.arange(window, dtype=float)
    xm0 = x0 - x0.mean()
    sxx0 = float(np.dot(xm0, xm0))

    cols = {}
    for code, df in panel.items():
        df_al = df.reindex(dates)
        close_s = df_al["close"]
        valid_mask = close_s.notna().values
        c_valid = close_s.dropna().values
        p_valid = ((df_al["open"] + df_al["high"] + df_al["low"] + close_s) / 4.0).dropna().values
        logp_valid = np.log(p_valid)
        csum = np.cumsum(c_valid)
        idx_arr = np.arange(1, len(c_valid) + 1)
        ma = np.where(idx_arr <= window, csum / idx_arr,
                      (csum - np.concatenate([np.zeros(window), csum[:-window]])) / window)
        bias_arr = c_valid / ma

        n = len(dates)
        b_out, s_out, e_out = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        v_cnt = 0
        for i in range(n):
            if valid_mask[i]:
                v_cnt += 1
            if v_cnt < window:
                continue
            st = v_cnt - window
            yb = bias_arr[st:v_cnt] / bias_arr[st]
            ym = yb - yb.mean()
            b_out[i] = float(np.dot(xm0, ym)) / sxx0 * 10000.0

            yc = c_valid[st:v_cnt] / c_valid[st]
            ym = yc - yc.mean()
            sxy = float(np.dot(xm0, ym))
            syy = float(np.dot(ym, ym))
            r2 = (sxy * sxy) / (sxx0 * syy) if syy > 0 else 0.0
            s_out[i] = 10000.0 * (sxy / sxx0) * r2

            lp = logp_valid[st:v_cnt]
            mom = 100.0 * (lp[-1] - lp[0])
            vol = float(np.abs(np.diff(lp)).sum())
            e_out[i] = mom * (abs(lp[-1] - lp[0]) / vol if vol > 0 else 0.0)

        cols[("bias", code)] = b_out
        cols[("slope", code)] = s_out
        cols[("eff", code)] = e_out

    fm = pd.DataFrame(cols, index=dates)
    fm.columns = pd.MultiIndex.from_tuples(fm.columns)
    return dates, fm


def composite_scores(fm: pd.DataFrame, weights: tuple) -> pd.DataFrame:
    total = None
    for fac, w in zip(("bias", "slope", "eff"), weights):
        f = fm[fac]
        std = f.std(axis=1).replace(0, np.nan)
        zfac = f.sub(f.mean(axis=1), axis=0).div(std, axis=0).fillna(0.0).where(f.notna())
        part = zfac * w
        total = part if total is None else total + part
    return total


def simple_mom_scores(panel: dict, dates: pd.Index, n: int) -> pd.DataFrame:
    closes = pd.DataFrame({c: df["close"] for c, df in panel.items()}).reindex(dates)
    raw = closes.pct_change(n, fill_method=None).where(closes.notna())
    std = raw.std(axis=1).replace(0, np.nan)
    return raw.sub(raw.mean(axis=1), axis=0).div(std, axis=0).fillna(0.0).where(raw.notna())


def ew6_benchmark(panel: dict, start: str) -> pd.Series:
    """真正等权买入持有（Buy & Hold，自然漂移不每日再平衡；停牌/缺报价沿用最后有效收盘价估值，
    恢复报价当日计入累计涨跌；若有新标的首次上市则在上市日一次性恢复等权）。"""
    dates = pd.Index(sorted({d for df in panel.values() for d in df.index}))
    raw = pd.DataFrame({c: df["close"] for c, df in panel.items()}).reindex(dates)
    listed = raw.notna().cummax()
    # 用最后有效收盘价估值（与 session_prices 一致），避免恢复报价当日漏计累计涨跌
    marked = raw.ffill().where(listed)
    sub = marked.loc[start:]
    nav = 1.0
    holdings = {}
    vals = []
    for i, d in enumerate(sub.index):
        avail = [c for c in sub.columns if pd.notna(sub.at[d, c])]
        if i == 0:
            holdings = {c: 1.0 / len(avail) for c in avail}
        else:
            prev_d = sub.index[i - 1]
            cur_vals = {c: w * (sub.at[d, c] / sub.at[prev_d, c]) for c, w in holdings.items()}
            tot = sum(cur_vals.values())
            nav *= tot
            holdings = {c: v / tot for c, v in cur_vals.items()}
            if set(avail) - set(holdings):
                holdings = {c: 1.0 / len(avail) for c in avail}
        vals.append(nav)
    return pd.Series(vals, index=pd.to_datetime(sub.index))


def run_perturbed_exec(scores: pd.DataFrame, panel: dict, params: Params, *,
                       start: str = "2020-01-01",
                       limit_check: bool = False,
                       adverse_alpha: float = 0.0,
                       fill_vwap: bool = False) -> dict:
    """基于日线 OHLC 的成交价扰动压力测试（与现行 backtest.py 25%/40日同口径，按扰动价精确结算份额）。

    - limit_check: 前复权开盘涨幅相对昨收按买卖方向逐笔检查（普通 ETF ±9.8%，159949 自 2020-08-24 起 ±19.8%）。
    - fill_vwap: 整篮按当日典型价 fp=(open+high+low+close)/4 实际卖出旧仓、买入新仓，并从 fp 盯市至收盘。
    - adverse_alpha: 买腿按 fp=open+α*max(0,high-open) 实际成交并从 fp 盯市至收盘，卖腿按 fp=open-α*max(0,open-low) 实际变现，未变动旧仓按开盘到收盘连续盯市。
    """
    dates = scores.index
    executable, opens, closes = session_prices(panel, dates)
    highs = pd.DataFrame({c: df["high"] for c, df in panel.items()}).reindex(dates).combine_first(closes)
    lows = pd.DataFrame({c: df["low"] for c, df in panel.items()}).reindex(dates).combine_first(closes)
    asset_rets = closes.pct_change() if params.vol_target > 0 else None

    prev_closes = closes.shift(1)
    lim_pct = pd.DataFrame(0.098, index=dates, columns=list(panel))
    if "159949" in lim_pct.columns:
        lim_pct.loc[dates >= "2020-08-24", "159949"] = 0.198
    open_ret = opens / prev_closes - 1.0
    cant_buy = (open_ret >= lim_pct) | ((opens == highs) & (highs == lows) & (open_ret > 0.09))
    cant_sell = (open_ret <= -lim_pct) | ((opens == highs) & (highs == lows) & (open_ret < -0.09))

    valid = dates[scores.notna().sum(axis=1) >= 2]
    start_pos = max(dates.searchsorted(start), dates.searchsorted(valid[0]))

    holdings = {}
    nav = 1.0
    nav_idx, nav_val = [], []
    buys, blocked_limit = 0, 0
    turnover_sum = 0.0
    pending, pending_ex, last_ex = None, None, None
    peaks, entry_px, banned = {}, {}, {}
    stop_pending = set()

    for i in range(start_pos, len(dates)):
        d = dates[i]
        traded_today = False
        if pending is not None:
            # 先按开盘价评估是否需要交易（以及漂移后的权重）
            prev_holdings = holdings
            prev_nav = nav
            if i > start_pos and holdings:
                cash_w = max(0.0, 1.0 - sum(holdings.values()))
                vals_op = {c: w * opens.at[d, c] / closes.at[dates[i - 1], c] for c, w in holdings.items()}
                tot_op = cash_w + sum(vals_op.values())
                nav_op = nav * tot_op
                h_op = {c: v / tot_op for c, v in vals_op.items()} if tot_op > 0 else {}
            else:
                nav_op = nav
                h_op = dict(holdings)

            same_names = set(pending) == set(h_op)
            same_tier = (pending_ex is None or last_ex is None or abs(pending_ex - last_ex) < 1e-6)
            if not (same_names and h_op and same_tier):
                changes = {c: pending.get(c, 0.0) - h_op.get(c, 0.0)
                           for c in set(pending) | set(h_op)}
                turnover = sum(abs(v) for v in changes.values())
                if turnover <= 1e-9:
                    if pending_ex is not None:
                        last_ex = pending_ex
                else:
                    can_exec = all(abs(ch) <= 1e-9 or pd.notna(executable.at[d, c])
                                   for c, ch in changes.items())
                    if can_exec and limit_check:
                        for c, ch in changes.items():
                            if ch > 1e-9 and bool(cant_buy.at[d, c]):
                                can_exec = False; blocked_limit += 1; break
                            if ch < -1e-9 and bool(cant_sell.at[d, c]):
                                can_exec = False; blocked_limit += 1; break
                    if can_exec:
                        traded_today = True
                        if fill_vwap:
                            # 整篮按当日典型价 fp=(O+H+L+C)/4 实际成交并从 fp 盯市至收盘
                            fp_map = {c: (opens.at[d, c] + highs.at[d, c] + lows.at[d, c] + closes.at[d, c]) / 4.0
                                      for c in set(pending) | set(prev_holdings)}
                            if i > start_pos and prev_holdings:
                                cash_w = max(0.0, 1.0 - sum(prev_holdings.values()))
                                vals_f = {c: w * fp_map[c] / closes.at[dates[i - 1], c] for c, w in prev_holdings.items()}
                                tot_f = cash_w + sum(vals_f.values())
                                nav_f = prev_nav * tot_f
                                h_f = {c: v / tot_f for c, v in vals_f.items()} if tot_f > 0 else {}
                            else:
                                nav_f = prev_nav
                                h_f = dict(prev_holdings)
                            to_real = sum(abs(pending.get(c, 0.0) - h_f.get(c, 0.0))
                                          for c in set(pending) | set(h_f))
                            nav_f *= (1.0 - params.commission * to_real)
                            turnover_sum += to_real
                            # 从 fp 盯市至收盘
                            cash_new = max(0.0, 1.0 - sum(pending.values()))
                            vals_c = {c: w * closes.at[d, c] / fp_map[c] for c, w in pending.items()}
                            tot_c = cash_new + sum(vals_c.values())
                            nav = nav_f * tot_c
                            holdings = {c: v / tot_c for c, v in vals_c.items()} if tot_c > 0 else {}
                        else:
                            # 开盘成交或不利追价 α：按真实买卖价精确结算卖出所得、买入份额与收盘估值
                            fp_map = {}
                            cash_usd = max(0.0, 1.0 - sum(h_op.values())) * nav_op
                            kept_usd_close = {}
                            sell_proceeds = 0.0
                            buy_targets = {}
                            for c in set(pending) | set(h_op):
                                op, hi, lo, cl = opens.at[d, c], highs.at[d, c], lows.at[d, c], closes.at[d, c]
                                old_w, new_w = h_op.get(c, 0.0), pending.get(c, 0.0)
                                ch = new_w - old_w
                                kept_w = min(old_w, new_w)
                                if kept_w > 0:
                                    kept_usd_close[c] = kept_w * nav_op * (cl / op)
                                if ch < -1e-9:
                                    fp_s = op - adverse_alpha * max(0.0, op - lo) if adverse_alpha > 0 else op
                                    fp_map[c] = fp_s
                                    # 卖出份额 = (-ch * nav_op / op)，按 fp_s 变现并扣单边手续费
                                    sell_usd = (-ch * nav_op) * (fp_s / op)
                                    sell_proceeds += sell_usd * (1.0 - params.commission)
                                elif ch > 1e-9:
                                    fp_b = op + adverse_alpha * max(0.0, hi - op) if adverse_alpha > 0 else op
                                    fp_map[c] = fp_b
                                    buy_targets[c] = ch
                                else:
                                    fp_map[c] = op
                            avail_cash = cash_usd + sell_proceeds
                            target_cash_usd = max(0.0, 1.0 - sum(pending.values())) * nav_op
                            buy_budget = max(0.0, avail_cash - target_cash_usd)
                            rem_cash = avail_cash - buy_budget
                            buy_w_sum = sum(buy_targets.values())
                            close_usd = dict(kept_usd_close)
                            if buy_w_sum > 0 and buy_budget > 0:
                                for c, bw in buy_targets.items():
                                    spend = buy_budget * (bw / buy_w_sum)
                                    net_spend = spend * (1.0 - params.commission)
                                    shares = net_spend / fp_map[c]
                                    close_usd[c] = close_usd.get(c, 0.0) + shares * closes.at[d, c]
                            nav = rem_cash + sum(close_usd.values())
                            holdings = {c: v / nav for c, v in close_usd.items()} if nav > 0 else {}
                            turnover_sum += turnover

                        for c in sorted(set(pending) | set(prev_holdings)):
                            old, new = prev_holdings.get(c, 0.0), pending.get(c, 0.0)
                            if old == 0 and new > 0:
                                buys += 1
                                peaks[c] = fp_map[c]
                                entry_px[c] = fp_map[c]
                            elif old > 0 and new == 0:
                                peaks.pop(c, None)
                                entry_px.pop(c, None)
                                if c in stop_pending:
                                    stop_pending.remove(c)
                                    banned[c] = i + params.stop_cd - 1
                        if pending_ex is not None:
                            last_ex = pending_ex
            pending = None
            pending_ex = None

        if not traded_today:
            # 未成交：昨收 -> 今开 -> 今收（合并等价于昨收 -> 今收，保持连续盯市漂移）
            if i > start_pos and holdings:
                cash_w = max(0.0, 1.0 - sum(holdings.values()))
                vals_op = {c: w * opens.at[d, c] / closes.at[dates[i - 1], c] for c, w in holdings.items()}
                tot_op = cash_w + sum(vals_op.values())
                nav *= tot_op
                if tot_op > 0:
                    holdings = {c: v / tot_op for c, v in vals_op.items()}
            if holdings:
                cash_w = max(0.0, 1.0 - sum(holdings.values()))
                vals_c = {c: w * closes.at[d, c] / opens.at[d, c] for c, w in holdings.items()}
                tot_c = cash_w + sum(vals_c.values())
                nav *= tot_c
                if tot_c > 0:
                    holdings = {c: v / tot_c for c, v in vals_c.items()}

        stopped = stop_pending.copy()
        if params.stop_pct > 0:
            for c in holdings:
                px = closes.at[d, c]
                peaks[c] = max(peaks.get(c, px), px)
                in_profit = (params.profit_trigger > 0 and c in entry_px
                             and peaks[c] / entry_px[c] - 1 >= params.profit_trigger)
                stop_c = params.profit_stop if in_profit else params.stop_pct
                if stop_c > 0 and px < peaks[c] * (1.0 - stop_c):
                    stopped.add(c)
                    stop_pending.add(c)

        cur_h = {c: w for c, w in holdings.items() if c not in stopped} if stopped else holdings
        row = scores.loc[d].dropna()
        if len(row) >= 2:
            exclude = {c for c, until in banned.items() if i < until} | stopped
            passed = {c: s for c, s in row.items() if c not in exclude}
            survivors = [c for c in cur_h if c in passed]
            cands = sorted((c for c in passed if c not in survivors), key=lambda c: -passed[c])
            while len(survivors) < params.top_k and cands:
                survivors.append(cands.pop(0))
            while cands and survivors:
                weakest = min(survivors, key=lambda c: row[c])
                if row[cands[0]] > row[weakest] + (params.threshold - 1.0) * abs(row[weakest]):
                    survivors.remove(weakest)
                    survivors.append(cands.pop(0))
                else:
                    break
            pending = {c: 1.0 / params.top_k for c in survivors}
            ex = 1.0
            if params.vol_target > 0 and pending:
                ex, _ = portfolio_vol_exposure(
                    asset_rets, pending, params.vol_target, params.vol_target_n, end_idx=i)
                pending = {c: w * ex for c, w in pending.items() if w * ex > 0}
            pending_ex = ex
        elif stopped:
            pending = cur_h
            pending_ex = sum(cur_h.values())

        nav_idx.append(d)
        nav_val.append(nav)

    return {
        "nav": pd.Series(nav_val, index=pd.to_datetime(nav_idx)),
        "buys": buys, "turnover": turnover_sum, "blocked_limit": blocked_limit,
    }


def perf(nav: pd.Series, s: str = None, e: str = None) -> dict:
    """计算区间绩效；子区间切片以区间前最后一个收盘净值为基期，不漏计首日收益。"""
    sub = nav.loc[s:e] if (s or e) else nav
    pos = nav.index.searchsorted(sub.index[0])
    has_prev = bool(s and pos > 0)
    anchor = nav.iloc[pos - 1] if has_prev else sub.iloc[0]
    anchored = pd.concat([pd.Series([anchor]), sub]) if has_prev else sub
    ret = anchored.pct_change().dropna()
    n = len(sub)
    ann = (sub.iloc[-1] / anchor) ** (252 / n) - 1 if n > 1 else 0.0
    dd = (anchored / anchored.cummax() - 1).min()
    sharpe = ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else 0.0
    calmar = ann / abs(dd) if dd < 0 else np.inf
    yr = {}
    prev = anchor
    for y, g in sub.groupby(sub.index.year):
        yr[int(y)] = g.iloc[-1] / prev - 1
        prev = g.iloc[-1]
    return {"ann": ann, "dd": dd, "sharpe": sharpe, "calmar": calmar,
            "worst_yr": min(yr.values()), "yr": yr}


def fmt_line(label: str, nav: pd.Series, buys: int = 0, splits: bool = True) -> str:
    full = perf(nav)
    if splits:
        si = perf(nav, "2014-01-01", "2021-12-31")
        so = perf(nav, "2022-01-01", "2026-12-31")
        return (f"{label:<26} | IS:{si['ann']:6.2%} {si['dd']:7.2%} Ca{si['calmar']:4.2f} | "
                f"OOS:{so['ann']:6.2%} {so['dd']:7.2%} Ca{so['calmar']:4.2f} | "
                f"ALL:{full['ann']:6.2%} {full['dd']:7.2%} Sh{full['sharpe']:4.2f} Ca{full['calmar']:4.2f} | 买{buys:3d}")
    return (f"{label:<26} | 年化{full['ann']:6.2%} 回撤{full['dd']:7.2%} "
            f"夏普{full['sharpe']:4.2f} 卡玛{full['calmar']:4.2f} 最差年{full['worst_yr']:+6.2%} | 买{buys:3d}")


def default_params(**overrides) -> Params:
    base = _params_from(_parse_args(["backtest"]))
    for k, v in overrides.items():
        setattr(base, k, v)
    return base


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--end", default="2026-12-18", help="统一数据截止日 (YYYY-MM-DD)")
    args = ap.parse_args()
    t0 = time.time()

    real, proxy = load_panels(args.end)
    d_re, fm_re = fast_factor_matrices(real, 25)
    sc_re = composite_scores(fm_re, (0.3, 0.3, 0.4))
    d_pr, fm_pr = fast_factor_matrices(proxy, 25)
    sc_pr = composite_scores(fm_pr, (0.3, 0.3, 0.4))

    p_def = default_params()  # 25%/40日, premium_limit=0
    p_prem = default_params(premium_limit=0.03)

    print(f"================ 0. 当前默认配置基线 (25%/40日, 截至 {args.end}) ================")
    r_re20 = run_backtest(sc_re, real, p_def, start="2020-01-01")
    r_re20_p = run_backtest(sc_re, real, p_prem, start="2020-01-01")
    r_re14 = run_backtest(sc_re, real, p_def, start="2014-01-01")
    r_pr14 = run_backtest(sc_pr, proxy, p_def, start="2014-01-01")
    r_pr14_p = run_backtest(sc_pr, proxy, p_prem, start="2014-01-01")

    # 校验 run_perturbed_exec(理想1bp) 与生产 backtest.run_backtest 一致（仅差 O(c^2) 复利手续费项）
    chk = run_perturbed_exec(sc_re, real, p_def, start="2020-01-01")
    assert (r_re20["nav"] - chk["nav"]).abs().max() < 1e-3

    print(fmt_line("REAL 2020起 (默认 无溢价)", r_re20["nav"], r_re20["metrics"]["调仓次数"], False))
    p20 = perf(r_re20["nav"])
    print("  逐年:", " / ".join(f"{y} {v:+.2%}" for y, v in p20["yr"].items()))
    print(f"  累计 {r_re20['metrics']['累计收益']} | 胜率 {r_re20['metrics']['持仓胜率']} | 现金 {r_re20['metrics']['平均现金仓位']}")
    print(fmt_line("REAL 2020起 (+3%溢价过滤)", r_re20_p["nav"], r_re20_p["metrics"]["调仓次数"], False),
          f"| 513100覆盖 {r_re20_p['premium_coverage'].get('513100',0)}/{len(r_re20_p['nav'])}")
    print(fmt_line("REAL 2014起 (默认 无溢价)", r_re14["nav"], r_re14["metrics"]["调仓次数"], True))
    print(fmt_line("PROXY 2014起 (默认 无溢价)", r_pr14["nav"], r_pr14["metrics"]["调仓次数"], True))
    print(fmt_line("PROXY 2014起 (+3%溢价过滤)", r_pr14_p["nav"], r_pr14_p["metrics"]["调仓次数"], True))

    # ================================================================
    # 1. REAL vs PROXY 在 2022~end 的逐日收益与交易核对
    # ================================================================
    print(f"\n================ 1. REAL vs PROXY 2022~{args.end} 逐日收益核对 ================")
    ret_re = r_re14["nav"].pct_change().loc["2022-01-01":]
    ret_pr = r_pr14["nav"].pct_change().loc["2022-01-01":]
    diff_s = (ret_re - ret_pr).abs().dropna()
    max_diff = float(diff_s.max())
    diff_days = diff_s[diff_s > 1e-12]
    print(f"OOS 日收益最大绝对误差: {max_diff:.2e} | 存在差异的天数 (>1e-12): {len(diff_days)}")
    if len(diff_days) > 0:
        first_d = diff_days.index[0]
        print(f"  首个差异日: {first_d.date()} (REAL={ret_re.loc[first_d]:+.6f}, PROXY={ret_pr.loc[first_d]:+.6f})")
        t_re = r_re14["trades"]
        t_pr = r_pr14["trades"]
        print("  REAL 该日前后交易:")
        print(t_re[(t_re["date"] >= "2021-12-15") & (t_re["date"] <= str(first_d.date()))].tail(6).to_string(index=False))
        print("  PROXY 该日前后交易:")
        print(t_pr[(t_pr["date"] >= "2021-12-15") & (t_pr["date"] <= str(first_d.date()))].tail(6).to_string(index=False))
    else:
        # 也核对 2022-01-01 起两边交易记录是否完全一致
        t_re22 = r_re14["trades"].query("date >= '2022-01-01'")[["date", "action", "code", "weight"]].reset_index(drop=True)
        t_pr22 = r_pr14["trades"].query("date >= '2022-01-01'")[["date", "action", "code", "weight"]].reset_index(drop=True)
        same_trades = len(t_re22) == len(t_pr22) and (t_re22[["date", "action", "code"]] == t_pr22[["date", "action", "code"]]).all().all()
        print(f"  2022 起逐日收益完全一致，交易序列完全一致: {same_trades} ({len(t_re22)} 笔)")

    # ================================================================
    # 2. 因子消融 + 资产消融 + 简单基准（全部使用当前默认 25%/40日, premium_limit=0）
    # ================================================================
    print(f"\n================ 2. 因子消融与简单基准 (25%/40日, 溢价关闭, 截至 {args.end}) ================")
    fac_specs = [
        ("全3因子 (0.3/0.3/0.4)", (0.3, 0.3, 0.4)),
        ("去乖离 (0 / 0.43 / 0.57)", (0.0, 3 / 7, 4 / 7)),
        ("去斜率 (0.43 / 0 / 0.57)", (3 / 7, 0.0, 4 / 7)),
        ("去效率 (0.5 / 0.5 / 0)", (0.5, 0.5, 0.0)),
        ("单因子: 纯乖离", (1.0, 0.0, 0.0)),
        ("单因子: 纯斜率", (0.0, 1.0, 0.0)),
        ("单因子: 纯效率", (0.0, 0.0, 1.0)),
    ]
    print("--- PROXY_10Y (2014起) ---")
    print(fmt_line("基准: 6资产等权买入持有", ew6_benchmark(proxy, "2014-01-01"), 0, True))
    for n in (25, 60, 120):
        r = run_backtest(simple_mom_scores(proxy, d_pr, n), proxy, p_def, start="2014-01-01")
        print(fmt_line(f"基准: 简单{n}日涨幅 Top2", r["nav"], r["metrics"]["调仓次数"], True))
    for label, wt in fac_specs:
        r = run_backtest(composite_scores(fm_pr, wt), proxy, p_def, start="2014-01-01")
        print(fmt_line(label, r["nav"], r["metrics"]["调仓次数"], True))

    print("\n--- REAL (2020起) ---")
    print(fmt_line("基准: 6资产等权买入持有", ew6_benchmark(real, "2020-01-01"), 0, False))
    for n in (25, 60):
        r = run_backtest(simple_mom_scores(real, d_re, n), real, p_def, start="2020-01-01")
        print(fmt_line(f"基准: 简单{n}日涨幅 Top2", r["nav"], r["metrics"]["调仓次数"], False))
    for label, wt in fac_specs:
        r = run_backtest(composite_scores(fm_re, wt), real, p_def, start="2020-01-01")
        print(fmt_line(label, r["nav"], r["metrics"]["调仓次数"], False))

    print(f"\n================ 3. 资产消融 Leave-One-ETF-Out (25%/40日, 溢价关闭, 截至 {args.end}) ================")
    print("--- PROXY_10Y (2014起) ---")
    print(fmt_line("完整 6 池", r_pr14["nav"], r_pr14["metrics"]["调仓次数"], True))
    for drop_c in CORE6:
        sub_p = {k: v for k, v in proxy.items() if k != drop_c}
        sub_sc = composite_scores(fm_pr.loc[:, pd.IndexSlice[:, list(sub_p)]], (0.3, 0.3, 0.4))
        r = run_backtest(sub_sc, sub_p, p_def, start="2014-01-01")
        print(fmt_line(f"移除 {drop_c}({NAMES[drop_c]})", r["nav"], r["metrics"]["调仓次数"], True))

    print("\n--- REAL (2020起) ---")
    print(fmt_line("完整 6 池", r_re20["nav"], r_re20["metrics"]["调仓次数"], False))
    for drop_c in CORE6:
        sub_p = {k: v for k, v in real.items() if k != drop_c}
        sub_sc = composite_scores(fm_re.loc[:, pd.IndexSlice[:, list(sub_p)]], (0.3, 0.3, 0.4))
        r = run_backtest(sub_sc, sub_p, p_def, start="2020-01-01")
        print(fmt_line(f"移除 {drop_c}({NAMES[drop_c]})", r["nav"], r["metrics"]["调仓次数"], False))

    # ================================================================
    # 4. 日线成交价扰动压力测试（25%/40日, premium_limit=0）
    # ================================================================
    print(f"\n================ 4. 日线成交价扰动压力测试 (25%/40日, 溢价关闭, 截至 {args.end}) ================")
    exec_specs = [
        ("开盘 1bp + 涨跌停检查",       dict(commission=0.0001, limit_check=True)),
        ("开盘 5bp + 涨跌停检查",       dict(commission=0.0005, limit_check=True)),
        ("开盘 10bp + 涨跌停检查",      dict(commission=0.0010, limit_check=True)),
        ("盘中均价 VWAP近似 + 3bp",     dict(commission=0.0003, limit_check=True, fill_vwap=True)),
        ("不利追价 α=0.15 + 3bp",      dict(commission=0.0003, limit_check=True, adverse_alpha=0.15)),
    ]
    print("--- REAL (2020起) Top2 vs Top1 ---")
    for k in (2, 1):
        for label, kw in exec_specs:
            p_k = default_params(top_k=k, commission=kw["commission"])
            r = run_perturbed_exec(
                sc_re, real, p_k, start="2020-01-01",
                limit_check=kw.get("limit_check", False),
                adverse_alpha=kw.get("adverse_alpha", 0.0),
                fill_vwap=kw.get("fill_vwap", False),
            )
            print(fmt_line(f"Top{k} {label}", r["nav"], r["buys"], False)
                  + f" | 挡单{r['blocked_limit']}次 换{r['turnover']:5.1f}")

    print(f"\n完成，耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
