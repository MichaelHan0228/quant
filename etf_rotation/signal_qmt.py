# -*- coding: utf-8 -*-
"""ETF 多因子动量轮动 —— 实盘信号工具 (QMT 版)

策略逻辑与 run.py / backtest.py 完全对齐：
  - 三因子横截面 Z-Score 加权 + 阈值调仓 + Top-K 等权
  - 移动止损（13%）+ 浮盈收紧止损（峰值浮盈 ≥20% 收紧为 8%）
  - 交易日历精确冷却计数（5 个交易日，跨节假日不失效）
  - 组合波动率目标（近 20 日策略年化波动 >20% 按 0.25 步进降仓留现金）
  - QDII 溢价过滤（默认 >3% 禁新买，已有持仓不强卖）

数据源换成本地 MiniQMT (xtquant) 前复权日线，替代腾讯接口，规避网络依赖：
  - 日线: xtdata.download_history_data + get_market_data_ex(dividend_type="front")
  - 溢价: 读取 data/{code}_premium.csv（由 fetch_premium.py 生成），
          也支持 --premium 513100:0.045 手动传入当日溢价，或 --refresh-premium 自动刷新

与回测版的实现说明：
  - 因子与波动率目标模拟均用纯 numpy/pandas 实现（QMT 的 py3.13 环境无 sklearn），
    与 factors.py / backtest.py 数学等价。
  - 移动止损/浮盈收紧需要持仓期峰值、入场成本价与冷却状态，持久化在
    state_qmt.json（每日收盘后传入 --holdings 运行即自动滚动更新）。
  - 本脚本只出信号、不下单；下单在 QMT 客户端手工执行。

⚠️ 运行环境: xtquant 二进制只支持 Python 3.6~3.13，且需先打开 MiniQMT 并登录:
    py -3.13 signal_qmt.py                                     # 仅看今日评分与目标仓位
    py -3.13 signal_qmt.py --holdings 512890,511260            # 传入当前持仓，出调仓指令
    py -3.13 signal_qmt.py --holdings 512890:0.375,511260:0.375 --entry-px 512890:1.05,511260:115.2
    py -3.13 signal_qmt.py --holdings 512890,511260 --premium 513100:0.045
"""
import argparse
import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from market_data import (MARKET_TZ, completed_through, market_now, qmt_dates,
                         session_prices, signal_session_issue)
from premium_data import MAX_AGE, QDII_CODES, premium_blocks, premium_history

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = Path(BASE) / "data"
STATE_FILE = os.path.join(BASE, "state_qmt.json")

sys.stdout.reconfigure(encoding="utf-8")

# 标的池（与 run.py 默认池一致）：512890/513100/518880/511260 沪市，159949/159985 深市
ETF_POOL = {
    "512890": "红利低波ETF",
    "159949": "创业板50ETF",
    "513100": "纳指ETF",
    "518880": "黄金ETF",
    "159985": "豆粕ETF",
    "511260": "十年国债ETF",
}
DEFAULT_CODES = list(ETF_POOL)


# ---------------------------------------------------------------- 因子（纯 numpy 版，与 factors.py 等价）

def _ols_slope_r2(y: np.ndarray, x: np.ndarray):
    """一元带截距 OLS：返回 (slope, R²)。R² = corr(x,y)²。"""
    xm = x - x.mean()
    ym = y - y.mean()
    sxx = float(np.dot(xm, xm))
    if sxx <= 0:
        return 0.0, 0.0
    sxy = float(np.dot(xm, ym))
    slope = sxy / sxx
    syy = float(np.dot(ym, ym))
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0 else 0.0
    return float(slope), float(r2)


def bias_momentum(close: pd.Series, bias_n: int, momentum_day: int) -> float:
    bias = close / close.rolling(window=bias_n, min_periods=1).mean()
    recent = bias.iloc[-momentum_day:]
    y = (recent / recent.iloc[0]).values
    slope, _ = _ols_slope_r2(y, np.arange(len(y), dtype=float))
    return slope * 10000


def slope_momentum(close: pd.Series, slope_n: int) -> float:
    seg = close.iloc[-slope_n:]
    y = (seg / seg.iloc[0]).values
    slope, r2 = _ols_slope_r2(y, np.arange(1, len(y) + 1, dtype=float))
    return 10000 * slope * r2


def efficiency_momentum(df: pd.DataFrame, eff_n: int) -> float:
    seg = df.iloc[-eff_n:]
    pivot = (seg["open"] + seg["high"] + seg["low"] + seg["close"]) / 4.0
    logp = np.log(pivot.values)
    momentum = 100 * (logp[-1] - logp[0])
    direction = abs(logp[-1] - logp[0])
    volatility = np.abs(np.diff(logp)).sum()
    er = direction / volatility if volatility > 0 else 0.0
    return momentum * er


def latest_scores(panel: dict, window: int, weights: tuple) -> pd.Series:
    """最新一根K线的三因子横截面 Z-Score 加权总分（index=code）。"""
    raw = {}
    for code, df in panel.items():
        if df["close"].notna().sum() < window:
            continue  # 自身历史不足 warmup，当日不在池内
        raw[code] = {
            "bias": bias_momentum(df["close"], window, window),
            "slope": slope_momentum(df["close"], window),
            "eff": efficiency_momentum(df, window),
        }
    fdf = pd.DataFrame(raw)          # index=(bias,slope,eff), columns=code
    if fdf.shape[1] < 2:
        raise RuntimeError(f"有效标的不足 2 只（{list(fdf.columns)}），无法横截面标准化")
    std = fdf.std(axis=1).replace(0, np.nan)
    z = fdf.sub(fdf.mean(axis=1), axis=0).div(std, axis=0).fillna(0.0)
    return (z.T * np.asarray(weights)).sum(axis=1)


def score_matrix(panel: dict, dates: pd.Index, window: int,
                 weights: tuple) -> pd.DataFrame:
    """逐日计算三因子横截面 Z-Score 加权总分矩阵（与 factors.py 等价，无 sklearn 依赖）。"""
    cols = {}
    for code, df in panel.items():
        df_al = df.reindex(dates)
        close = df_al["close"]
        valid_cnt = close.notna().cumsum()
        b, s, e = [], [], []
        for i in range(len(dates)):
            if valid_cnt.iloc[i] < window:
                b.append(np.nan); s.append(np.nan); e.append(np.nan)
                continue
            win_close = close.iloc[:i + 1].dropna()
            win_df = df_al.iloc[:i + 1].dropna(subset=["close"])
            b.append(bias_momentum(win_close, window, window))
            s.append(slope_momentum(win_close, window))
            e.append(efficiency_momentum(win_df, window))
        cols[("bias", code)] = b
        cols[("slope", code)] = s
        cols[("eff", code)] = e
    fm = pd.DataFrame(cols, index=dates)
    fm.columns = pd.MultiIndex.from_tuples(fm.columns)
    total = None
    for fac, w in zip(("bias", "slope", "eff"), weights):
        f = fm[fac]
        std = f.std(axis=1).replace(0, np.nan)
        zfac = f.sub(f.mean(axis=1), axis=0).div(std, axis=0)
        zfac = zfac.fillna(0.0).where(f.notna(), other=np.nan)
        part = zfac * w
        total = part if total is None else total + part
    return total


# ---------------------------------------------------------------- 调仓逻辑（与 backtest._target_weights 一致）

def _need_switch(best_score: float, hold_score: float, threshold: float) -> bool:
    margin = (threshold - 1.0) * abs(hold_score)
    return best_score > hold_score + margin


def target_weights(scores: pd.Series, holdings: dict, top_k: int,
                   threshold: float, exclude: set = None,
                   no_buy: set = None) -> dict:
    """阈值机制：先填空位，位满后挑战者须超过最弱持仓 + (threshold-1)×|其分数| 才挤入。

    no_buy 中的标的禁止作为新挑战者买入，但已有持仓保留（用于 QDII 溢价过滤）。
    """
    exclude = exclude or set()
    no_buy = no_buy or set()
    passed = {c: s for c, s in scores.dropna().items() if c not in exclude}
    survivors = [c for c in holdings if c in passed]
    cands = sorted((c for c in passed if c not in survivors and c not in no_buy),
                   key=lambda c: -passed[c])
    while len(survivors) < top_k and cands:
        survivors.append(cands.pop(0))
    while cands and survivors:
        weakest = min(survivors, key=lambda c: scores[c])
        if _need_switch(scores[cands[0]], scores[weakest], threshold):
            survivors.remove(weakest)
            survivors.append(cands.pop(0))
        else:
            break
    return {c: 1.0 / top_k for c in survivors}


# ---------------------------------------------------------------- 溢价 / 波动率目标 / 冷却辅助

def parse_kv_floats(spec: str) -> dict:
    """解析 '512890:1.05,511260:115.2' 为 {code: float}。"""
    out = {}
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"格式应为 代码:数值，收到: {item}")
        code, val = item.split(":", 1)
        out[code.strip()] = float(val.strip())
    return out


def parse_holdings(spec: str, default_w: float,
                   saved_weights: dict = None) -> tuple:
    """解析 --holdings：支持 '512890,511260' 或 '512890:0.375,511260:0.375'。"""
    saved_weights = saved_weights or {}
    codes, weights = [], {}
    if not spec:
        return codes, weights
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            c, w = item.split(":", 1)
            c = c.strip()
            weights[c] = float(w.strip())
        else:
            c = item
            weights[c] = float(saved_weights.get(c, default_w))
        if c not in codes:
            codes.append(c)
    return codes, weights


def load_premium_data(codes: list, dates: pd.Index,
                      manual: dict = None,
                      data_dir: Path = DATA_DIR, decision_at=None) -> tuple:
    """Load decision-time premiums and apply today's manual quotes."""
    premium_df, latest_info = premium_history(codes, dates, data_dir, decision_at)
    for c, val in (manual or {}).items():
        if not np.isfinite(val):
            raise ValueError(f"{c} 的手动溢价率无效")
        if c in codes:
            latest_info[c] = ("manual", float(val), 0)
            premium_df.loc[dates[-1], c] = float(val)
    return premium_df, latest_info


def active_cooldowns(banned: dict, dates: pd.Index,
                     last_date: pd.Timestamp) -> dict:
    """按交易日历计算仍在冷却期的标的，返回 {code: remaining_trading_days}。

    正常次日开盘成交时，第 i 日止损，banned[c] = i + cd，
    当日(elapsed=0)及之后 cd-1 个交易日均排除，第 cd 个交易日(elapsed==cd)解禁。
    延迟成交时以实际退出前一交易日为起算日。
    同时兼容旧版 state_qmt.json 的自然日字符串格式 'YYYY-MM-DD'。
    """
    cal = dates[dates <= last_date]
    last_str = last_date.strftime("%Y-%m-%d")
    active = {}
    for c, rec in (banned or {}).items():
        if isinstance(rec, dict) and "stop_date" in rec:
            stop_dt = pd.Timestamp(rec["stop_date"])
            cd = int(rec.get("cd", 5))
            elapsed = int((cal > stop_dt).sum())
            rem = cd - elapsed
            if rem > 0:
                active[c] = rem
        elif isinstance(rec, str):
            if rec >= last_str:
                rem = max(1, int((cal <= pd.Timestamp(rec)).sum() - len(cal)) + 1)
                active[c] = rem
    return active


def simulate_vol_exposure(scores_df: pd.DataFrame, panel: dict,
                          top_k: int, threshold: float,
                          stop_pct: float, stop_cd: int,
                          profit_trigger: float, profit_stop: float,
                          vol_target: float, vol_target_n: int,
                          premium_df: pd.DataFrame = None,
                          premium_limit: float = 0.0) -> tuple:
    """在最近历史窗口上按 backtest.py 同口径滚动推演策略净值，计算组合波动率目标仓位系数。

    返回 (exposure, realized_vol)：
      - exposure: 量化后的总仓位系数（0.25 步进，0.0 ~ 1.0）
      - realized_vol: 策略近 vol_target_n 日年化实现波动率（样本不足时返回 None）
    """
    if vol_target <= 0:
        return 1.0, None
    dates = scores_df.index
    valid = dates[scores_df.notna().sum(axis=1) >= 2]
    if len(valid) <= vol_target_n + 1:
        return 1.0, None

    executable, opens, closes = session_prices(panel, dates)
    start_pos = dates.searchsorted(valid[0])

    holdings = {}
    nav = 1.0
    nav_val = []
    pending = None
    pending_ex = None
    last_ex = None
    peaks = {}
    entry_px = {}
    banned = {}
    stop_pending = set()
    last_ex_out, last_realized = 1.0, None

    for i in range(start_pos, len(dates)):
        d = dates[i]
        if i > start_pos and holdings:
            cash_w = max(0.0, 1.0 - sum(holdings.values()))
            vals = {c: w * opens.at[d, c] / closes.at[dates[i - 1], c]
                    for c, w in holdings.items()}
            tot = cash_w + sum(vals.values())
            nav *= tot
            if tot > 0:
                holdings = {c: v / tot for c, v in vals.items()}
        if pending is not None:
            same_names = set(pending) == set(holdings)
            same_tier = (pending_ex is None or last_ex is None
                         or abs(pending_ex - last_ex) < 1e-6)
            if not (same_names and holdings and same_tier):
                changes = {c: abs(pending.get(c, 0) - holdings.get(c, 0))
                           for c in set(pending) | set(holdings)}
                turnover = sum(changes.values())
                if turnover <= 1e-9:
                    if pending_ex is not None:
                        last_ex = pending_ex
                elif all(change <= 1e-9 or pd.notna(executable.at[d, c])
                         for c, change in changes.items()):
                    nav *= 1 - 0.0001 * turnover
                    for c in sorted(set(pending) | set(holdings)):
                        old, new = holdings.get(c, 0), pending.get(c, 0)
                        if old == 0 and new > 0:
                            peaks[c] = opens.at[d, c]
                            entry_px[c] = opens.at[d, c]
                        elif old > 0 and new == 0:
                            peaks.pop(c, None)
                            entry_px.pop(c, None)
                            if c in stop_pending:
                                stop_pending.remove(c)
                                banned[c] = i + stop_cd - 1
                    holdings = pending
                    if pending_ex is not None:
                        last_ex = pending_ex
            pending = None
            pending_ex = None
        if holdings:
            cash_w = max(0.0, 1.0 - sum(holdings.values()))
            vals = {c: w * closes.at[d, c] / opens.at[d, c]
                    for c, w in holdings.items()}
            tot = cash_w + sum(vals.values())
            nav *= tot
            if tot > 0:
                holdings = {c: v / tot for c, v in vals.items()}

        stopped = stop_pending.copy()
        if stop_pct > 0:
            for c in holdings:
                peaks[c] = max(peaks.get(c, closes.at[d, c]), closes.at[d, c])
                in_profit = (profit_trigger > 0 and c in entry_px
                             and peaks[c] / entry_px[c] - 1 >= profit_trigger)
                stop_c = profit_stop if in_profit else stop_pct
                if stop_c > 0 and closes.at[d, c] < peaks[c] * (1 - stop_c):
                    stopped.add(c)
                    stop_pending.add(c)

        cur_holdings = ({c: w for c, w in holdings.items() if c not in stopped}
                        if stopped else holdings)

        row = scores_df.loc[d].dropna()
        if len(row) >= 2:
            exclude = {c for c, until in banned.items() if i < until} | stopped
            no_buy = set()
            if premium_df is not None and premium_limit > 0:
                no_buy = premium_blocks(premium_df.iloc[i].reindex(row.index), premium_limit)
            pending = target_weights(row, cur_holdings, top_k, threshold,
                                     exclude, no_buy)
            ex = 1.0
            realized = None
            if len(nav_val) > vol_target_n:
                r = (pd.Series(nav_val).pct_change().dropna()
                     .iloc[-vol_target_n:])
                realized = float(r.std()) * np.sqrt(252)
                if realized > 0:
                    ex = min(1.0, vol_target / realized)
            ex = round(ex * 4) / 4.0
            if pending:
                pending = {c: w * ex for c, w in pending.items() if w * ex > 0}
            pending_ex = ex
            last_ex_out, last_realized = ex, realized
        elif stopped:
            pending = cur_holdings
            pending_ex = sum(cur_holdings.values())

        nav_val.append(nav)

    return last_ex_out, last_realized


def _fmt_pct(w: float) -> str:
    pct = w * 100
    return f"{pct:.0f}%" if abs(pct - round(pct)) < 1e-6 else f"{pct:.1f}%"


# ---------------------------------------------------------------- QMT 数据

def _qmt_code(code: str) -> str:
    return f"{code}.SH" if code.startswith("5") else f"{code}.SZ"


def fetch_panel(codes: list, days: int = 260) -> dict:
    """MiniQMT 前复权日线。返回 {code: DataFrame(open, close, high, low)}，index=date。"""
    from xtquant import xtdata
    try:
        xtdata.enable_hello = False
    except Exception:
        pass
    now = market_now()
    start = (now - timedelta(days=days)).strftime("%Y%m%d")
    cutoff = completed_through(now)
    end = cutoff.replace("-", "")
    panel = {}
    for code in codes:
        qc = _qmt_code(code)
        xtdata.download_history_data(qc, period="1d", start_time=start, end_time=end)
        d = xtdata.get_market_data_ex(
            [], [qc], period="1d", start_time=start, end_time=end,
            dividend_type="front", fill_data=False)
        df = d[qc]
        if df.empty:
            raise RuntimeError(f"{qc} 无数据，MiniQMT 是否已登录？")
        dates = qmt_dates(df.index)
        out = pd.DataFrame({
            "date": dates,
            "open": df["open"].astype(float).values,
            "close": df["close"].astype(float).values,
            "high": df["high"].astype(float).values,
            "low": df["low"].astype(float).values,
            "volume": df["volume"].astype(float).values,
        })
        out = out[(out["date"] <= pd.Timestamp(cutoff)) &
                  out[["open", "close", "high", "low", "volume"]].gt(0).all(axis=1)]
        out = out.drop_duplicates("date").sort_values("date").set_index("date")
        if out.empty:
            raise RuntimeError(f"{qc} 没有已收盘且有成交的日线")
        panel[code] = out
        print(f"  {ETF_POOL.get(code, code)}({qc}): "
              f"{out.index[0].date()} ~ {out.index[-1].date()}, {len(out)} 根")
    return panel


# ---------------------------------------------------------------- 止损状态持久化

def load_state(path: str = STATE_FILE) -> dict:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("peaks", {})
        data.setdefault("entry_px", {})
        data.setdefault("banned", {})
        data.setdefault("weights", {})
        return data
    return {"peaks": {}, "entry_px": {}, "banned": {}, "weights": {}}


def save_state(state: dict, path: str = STATE_FILE):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as tmp:
        temp_path = Path(tmp.name)
    try:
        temp_path.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------- 核心信号计算（可独立单测）

def evaluate_signal(panel: dict, codes: list, state: dict,
                    holdings_spec: str = None,
                    entry_px_override: dict = None,
                    top_k: int = 2,
                    threshold: float = 1.5,
                    stop_pct: float = 0.13,
                    stop_cd: int = 5,
                    profit_trigger: float = 0.20,
                    profit_stop: float = 0.08,
                    vol_target: float = 0.20,
                    vol_target_n: int = 20,
                    premium_limit: float = 0.03,
                    premium_manual: dict = None,
                    weights: tuple = (0.3, 0.3, 0.4),
                    window: int = 25,
                    data_dir: Path = DATA_DIR, decision_at=None,
                    confirm_fill: bool = False, peak_px_override: dict = None) -> dict:
    """执行完整的实盘信号评估，返回结构化结果字典与更新后的 state。"""
    if decision_at is not None:
        cutoff = pd.Timestamp(completed_through(pd.Timestamp(decision_at).tz_convert(MARKET_TZ)))
        panel = {c: panel[c].loc[:cutoff] for c in codes}
    if any(panel[c].empty for c in codes):
        raise RuntimeError("标的缺少已完成的交易日")
    last_dates = {c: panel[c].index[-1] for c in codes}
    common = panel[codes[0]].index
    for c in codes[1:]:
        common = common.intersection(panel[c].index)
    if common.empty:
        raise RuntimeError("标的没有共同完成的交易日")
    common_last, max_last = common.max(), max(last_dates.values())
    date_warning = None
    if max_last > common_last:
        behind = [c for c, dt in last_dates.items() if dt < max_last]
        date_warning = (
            f"行情日期未对齐（{','.join(behind)} 未更新至 {max_last.date()}），"
            f"仅预览共同交易日 {common_last.date()}"
        )
        panel = {c: panel[c].loc[:common_last] for c in codes}

    union = None
    for c in codes:
        idx = panel[c].index
        union = idx if union is None else union.union(idx)
    dates = union.sort_values()
    last_date = dates[-1]
    last_date_str = last_date.strftime("%Y-%m-%d")
    closes = {c: float(panel[c]["close"].loc[:last_date].iloc[-1]) for c in codes}

    previous = state if state.get("version") == 2 else {}
    saved_weights = previous.get("weights", {})
    pending_order = previous.get("pending")
    if holdings_spec is None:
        holding_codes, hold_weights = list(saved_weights), dict(saved_weights)
    else:
        fallback = pending_order["target"] if confirm_fill and pending_order else saved_weights
        holding_codes, hold_weights = parse_holdings(holdings_spec, 1.0 / top_k, fallback)
    if (len(hold_weights) > top_k or set(hold_weights) - set(codes)
            or any(not np.isfinite(w) or w <= 0 for w in hold_weights.values())
            or sum(hold_weights.values()) > 1 + 1e-6):
        raise ValueError("当前持仓需在标的池内，持仓数、权重须符合组合约束")
    if previous.get("last_date", "") > last_date_str:
        raise ValueError("行情日期早于已保存的实盘状态")
    applied_exposure = previous.get("applied_exposure")
    if confirm_fill:
        if (holdings_spec is None or not pending_order
                or pending_order["date"] >= last_date_str
                or set(pending_order["target"]) != set(hold_weights)):
            raise ValueError("确认成交时需提供实际持仓，且应与上一交易日已保存的目标成分一致")
        applied_exposure = pending_order["exposure"]
        pending_order = None
    if applied_exposure is None and hold_weights:
        # First observation: estimate the prior tier once from supplied weights.
        initial_exposure = sum(hold_weights.values()) * top_k / len(hold_weights)
        applied_exposure = min(1.0, round(initial_exposure * 4) / 4)

    peaks = {c: px for c, px in previous.get("peaks", {}).items() if c in hold_weights}
    entry_px = {c: px for c, px in previous.get("entry_px", {}).items() if c in hold_weights}
    for overrides, values in ((entry_px_override, entry_px), (peak_px_override, peaks)):
        for c, px in (overrides or {}).items():
            if c not in hold_weights or not np.isfinite(px) or px <= 0:
                raise ValueError(f"{c} 的持仓价格覆盖值无效")
            values[c] = float(px)

    banned = dict(previous.get("banned", {}))
    stop_orders = dict(previous.get("stop_orders", {}))
    for c in list(stop_orders):
        if c not in hold_weights:
            # A confirmed exit on this session retains the original 5-session convention.
            banned[c] = {"stop_date": dates[-2].strftime("%Y-%m-%d"), "cd": stop_orders.pop(c)["cd"]}

    # ---- 1. 移动止损 + 浮盈收紧检查 ----
    holding_status = []
    stopped = list(stop_orders)
    missing_entry_px = []
    if stop_pct > 0 or profit_trigger > 0:
        for c in holding_codes:
            if c not in closes:
                continue
            cur = closes[c]
            observed_closes = panel[c]["close"]
            if c in saved_weights:
                observed_closes = observed_closes.loc[previous["last_date"]:]
            else:
                observed_closes = observed_closes.iloc[-1:]
            peak = max(float(peaks.get(c, 0) or 0), float(entry_px.get(c, 0)),
                       float(observed_closes.max()), cur)
            peaks[c] = peak
            ep = float(entry_px.get(c, 0) or 0)
            if ep <= 0:
                missing_entry_px.append(c)
            peak_gain = peak / ep - 1 if ep > 0 else 0.0
            in_profit = profit_trigger > 0 and peak_gain >= profit_trigger
            stop_c = profit_stop if in_profit else stop_pct
            dd = cur / peak - 1 if peak > 0 else 0.0
            hit = c in stop_orders or (stop_c > 0 and cur < peak * (1 - stop_c))
            holding_status.append({
                "code": c, "close": cur, "entry_px": ep, "peak": peak,
                "peak_gain": peak_gain, "dd": dd, "in_profit": in_profit,
                "stop_line": stop_c, "hit": hit,
            })
            if hit:
                if c not in stop_orders:
                    stopped.append(c)
                    stop_orders[c] = {"date": last_date_str, "cd": stop_cd}

    active_holdings = [c for c in holding_codes if c not in stopped]

    # ---- 2. 交易日历精确冷却 ----
    cooldowns = active_cooldowns(banned, dates, last_date)
    exclude = set(cooldowns) | set(stopped)

    # ---- 3. QDII 溢价率检查 ----
    premium_df, prem_info = load_premium_data(
        codes, dates, manual=premium_manual, data_dir=data_dir, decision_at=decision_at)
    no_buy = set()
    prem_warnings = []
    if premium_limit > 0:
        no_buy = premium_blocks(premium_df.iloc[-1], premium_limit)
        for c in codes:
            if c in prem_info:
                p_date, p_val, lag = prem_info[c]
                if lag > MAX_AGE:
                    prem_warnings.append(
                        f"{c} 溢价数据滞后 {lag} 个交易日（{p_date}，{p_val:.2%}），新开仓待确认")
            elif c in QDII_CODES:
                prem_warnings.append(
                    f"{c} 缺少已验证可用的溢价数据，新开仓待确认")

    # ---- 4. 因子评分 + 组合波动率目标 ----
    scores_df = score_matrix(panel, dates, window, weights)
    scores = scores_df.loc[last_date].dropna()
    if len(scores) < 2:
        raise RuntimeError(f"有效标的不足 2 只（{list(scores.index)}），无法横截面标准化")

    replay_premium = None
    if vol_target > 0 and premium_limit > 0:
        replay_premium, _ = premium_history(codes, dates, data_dir, estimate_history=True)
    exposure, realized_vol = simulate_vol_exposure(
        scores_df, panel, top_k=top_k, threshold=threshold,
        stop_pct=stop_pct, stop_cd=stop_cd,
        profit_trigger=profit_trigger, profit_stop=profit_stop,
        vol_target=vol_target, vol_target_n=vol_target_n,
        premium_df=replay_premium, premium_limit=premium_limit,
    )

    # ---- 5. 目标持仓与权重 ----
    hold_dict = {c: hold_weights[c] for c in active_holdings if c in scores.index}
    base_target = target_weights(scores, hold_dict, top_k, threshold,
                                 exclude=exclude, no_buy=no_buy)
    target = {c: w * exposure for c, w in base_target.items() if w * exposure > 0}

    # 原始持仓字典（含今日触发止损待卖出的标的，用于展示清晰调仓指令）
    orig_hold_dict = hold_weights

    # State describes the broker holdings observed today, plus a separate order.
    rebalance = (set(target) != set(hold_weights)
                 or (bool(target) and exposure != applied_exposure))
    if rebalance:
        pending_order = {"date": last_date_str, "target": target, "exposure": exposure}
    else:
        pending_order = None
    kept_banned = {c: banned[c] for c in banned if c in cooldowns}
    new_state = {
        "version": 2,
        "last_date": last_date_str,
        "peaks": peaks,
        "entry_px": entry_px,
        "weights": hold_weights,
        "applied_exposure": applied_exposure,
        "banned": kept_banned,
        "stop_orders": stop_orders,
        "pending": pending_order,
    }

    return {
        "last_date": last_date,
        "date_warning": date_warning,
        "closes": closes,
        "scores": scores,
        "holding_status": holding_status,
        "missing_entry_px": missing_entry_px,
        "stopped": stopped,
        "cooldowns": cooldowns,
        "exclude": exclude,
        "prem_info": prem_info,
        "no_buy": no_buy,
        "prem_warnings": prem_warnings,
        "exposure": exposure,
        "realized_vol": realized_vol,
        "orig_hold_dict": orig_hold_dict,
        "hold_dict": hold_dict,
        "target": target,
        "rebalance": rebalance,
        "new_state": new_state,
    }


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(prog="signal_qmt.py")
    ap.add_argument("--holdings", default=None,
                    help="当前持仓，如 512890,511260 或 512890:0.375,511260:0.375（空仓传 \"\"）")
    ap.add_argument("--entry-px", default="",
                    help="持仓建仓成本价（浮盈收紧止损用），如 512890:1.05,511260:115.2")
    ap.add_argument("--peak-px", default="", help="初始化持仓时补录已核实的最高收盘价")
    ap.add_argument("--confirm-fill", action="store_true",
                    help="确认此前保存的目标已成交，配合 --holdings 传入实际持仓")
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=1.5)
    ap.add_argument("--stop", type=float, default=0.13, help="基础移动止损比例，0=关闭")
    ap.add_argument("--stop-cd", type=int, default=5, help="止损后冷却交易日数（按交易日历精确计数）")
    ap.add_argument("--profit-lock", default="0.20,0.08",
                    help="浮盈收紧止损 '触发收益,收紧止损'（默认 0.20,0.08；0,0=关闭）")
    ap.add_argument("--vol-target", type=float, default=0.20,
                    help="组合年化目标波动率（默认 0.20，超出按0.25步进降仓留现金；0=关闭）")
    ap.add_argument("--vol-target-n", type=int, default=20,
                    help="组合实现波动率回望交易日数（默认 20）")
    ap.add_argument("--premium-limit", type=float, default=0.03,
                    help="QDII 溢价率上限（默认 0.03，超限禁新买、不强卖持仓；0=关闭）")
    ap.add_argument("--premium", default="",
                    help="手动覆盖当日溢价率，如 513100:0.045（优先于 data/{code}_premium.csv）")
    ap.add_argument("--refresh-premium", action="store_true",
                    help="先联网调用 fetch_premium.py 刷新池内 QDII 溢价率 CSV")
    ap.add_argument("--weights", default="0.3,0.3,0.4")
    ap.add_argument("--window", type=int, default=25)
    ap.add_argument("--days", type=int, default=260,
                    help="拉取 QMT 历史日线自然日数（默认 260，约 175 个交易日）")
    ap.add_argument("--codes", default=",".join(DEFAULT_CODES))
    ap.add_argument("--no-save", action="store_true", help="只看不写入 state_qmt.json")
    args = ap.parse_args()

    weights = tuple(float(x) for x in args.weights.split(","))
    assert len(weights) == 3, "--weights 需要3个值"
    profit_trigger, profit_stop = (float(x) for x in args.profit_lock.split(","))
    codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    entry_px_override = parse_kv_floats(args.entry_px)
    peak_px_override = parse_kv_floats(args.peak_px)
    premium_manual = parse_kv_floats(args.premium)

    if args.refresh_premium and args.premium_limit > 0:
        from fetch_premium import fetch_premium
        for c in codes:
            if c in QDII_CODES:
                print(f"刷新 {c}({ETF_POOL.get(c, c)}) 溢价率...")
                fetch_premium(c)

    print("加载 QMT 日线数据（前复权）...")
    panel = fetch_panel(codes, days=args.days)
    state = load_state()
    now = market_now()
    session_issue = signal_session_issue(
        (panel[c].index[-1] for c in codes), now, state_date=state.get("last_date"))
    if args.confirm_fill and session_issue:
        ap.error(f"无法确认成交：{session_issue}")
    if state.get("version") != 2 and state.get("last_date"):
        print("旧版状态将按实际持仓重新建档，请用 --entry-px / --peak-px 补录已核实的价格。")

    res = evaluate_signal(
        panel=panel, codes=codes, state=state,
        holdings_spec=args.holdings,
        entry_px_override=entry_px_override,
        top_k=args.top_k, threshold=args.threshold,
        stop_pct=args.stop, stop_cd=args.stop_cd,
        profit_trigger=profit_trigger, profit_stop=profit_stop,
        vol_target=args.vol_target, vol_target_n=args.vol_target_n,
        premium_limit=args.premium_limit, premium_manual=premium_manual,
        weights=weights, window=args.window, decision_at=now,
        confirm_fill=args.confirm_fill, peak_px_override=peak_px_override,
    )

    last_date = res["last_date"]
    closes = res["closes"]
    scores = res["scores"]
    exclude = res["exclude"]
    no_buy = res["no_buy"]
    prem_info = res["prem_info"]
    cooldowns = res["cooldowns"]
    orig_hold = res["orig_hold_dict"]
    active_hold = res["hold_dict"]
    target = res["target"]

    # ---- 输出日期对齐提醒 ----
    if res["date_warning"]:
        print(f"\n⚠️ {res['date_warning']}")

    # ---- 输出止损与浮盈状态 ----
    if res["holding_status"]:
        print("\n持仓止损检查：")
        for st in res["holding_status"]:
            c = st["code"]
            tag = (f"浮盈收紧 {st['stop_line']:.0%}" if st["in_profit"]
                   else f"基础止损 {st['stop_line']:.0%}")
            flag = "  ⚠️ 触发止损→清仓" if st["hit"] else ""
            cost = f"{st['entry_px']:.3f}" if st["entry_px"] > 0 else "待录入"
            print(f"  {c}({ETF_POOL.get(c, c)}): 成本 {cost} | "
                  f"峰值 {st['peak']:.3f}({st['peak_gain']:+.1%}) | "
                  f"收盘 {st['close']:.3f}(回撤 {st['dd']:+.2%}) | {tag}{flag}")
        if res["missing_entry_px"] and profit_trigger > 0:
            miss = ",".join(res["missing_entry_px"])
            print(f"  提示: {miss} 尚无历史成本价。用 --entry-px 补录以启用浮盈收紧。")

    # ---- 输出溢价提醒 ----
    for msg in res["prem_warnings"]:
        print(f"⚠️ 溢价提醒: {msg}")

    # ---- 输出评分表 ----
    statuses = []
    prems = []
    for c in scores.index:
        tags = []
        if c in res["stopped"]:
            tags.append(f"今日止损(冷{args.stop_cd}日)")
        elif c in cooldowns:
            tags.append(f"冷却中(余{cooldowns[c]}交易日)")
        elif c in active_hold:
            tags.append("持仓")
        if c in no_buy:
            tags.append("溢价禁买")
        statuses.append("/".join(tags))
        prems.append(f"{prem_info[c][1]:+.2%}" if c in prem_info else "-")

    table = pd.DataFrame({
        "代码": scores.index,
        "名称": [ETF_POOL.get(c, c) for c in scores.index],
        "总分": scores.values.round(3),
        "最新收盘": [closes[c] for c in scores.index],
        "溢价率": prems,
        "状态": statuses,
    }).sort_values("总分", ascending=False)
    print(f"\n===== {last_date.date()} 收盘评分 =====")
    print(table.to_string(index=False))

    # ---- 输出波动率目标 ----
    if args.vol_target > 0:
        rv = res["realized_vol"]
        ex = res["exposure"]
        if rv is None:
            print(f"\n波动率目标({args.vol_target:.0%}/{args.vol_target_n}日): "
                  f"历史样本不足，维持满仓 100%")
        elif ex < 1.0:
            print(f"\n⚠️ 波动率目标({args.vol_target:.0%}/{args.vol_target_n}日): "
                  f"策略近{args.vol_target_n}日年化波动 {rv:.1%} > {args.vol_target:.0%} "
                  f"→ 目标总仓位降档至 {_fmt_pct(ex)}（现金 {_fmt_pct(1 - ex)}）")
        else:
            print(f"\n波动率目标({args.vol_target:.0%}/{args.vol_target_n}日): "
                  f"策略近{args.vol_target_n}日年化波动 {rv:.1%} ≤ {args.vol_target:.0%} "
                  f"→ 维持目标总仓位 100%")

    # ---- 输出调仓指令 ----
    def _fmt(h):
        if not h:
            return "空仓"
        body = ",".join(f"{c}({ETF_POOL.get(c, c)})x{_fmt_pct(w)}"
                        for c, w in h.items())
        cash = 1.0 - sum(h.values())
        return f"{body}（现金 {_fmt_pct(cash)}）" if cash > 1e-4 else body

    print(f"\n信号：当前持仓 [{_fmt(orig_hold)}] → 目标持仓 [{_fmt(target)}]")
    if session_issue:
        print(f"      {session_issue}，本次仅预览。")
    elif args.holdings is None:
        print("      传入 --holdings 后可生成基于实际持仓的调仓指令。")
    elif not res["rebalance"]:
        print("      无需调仓（成分与总仓位档位未变，允许持仓权重自然漂移）")
    else:
        diff = [c for c in sorted(set(target) | set(orig_hold))
                if abs(target.get(c, 0) - orig_hold.get(c, 0)) > 1e-4]
        if not diff:
            print("      当前权重已达到新档位，可在下一次记录时确认档位。")
        else:
            for c in diff:
                old, new = orig_hold.get(c, 0.0), target.get(c, 0.0)
                action = "买入/加仓" if new > old else ("卖出/清仓" if new == 0 else "减仓")
                print(f"      下个交易日开盘{action} {c}({ETF_POOL.get(c, c)}) "
                      f"仓位 {_fmt_pct(old)}→{_fmt_pct(new)}")

    # ---- 状态落盘（避免未传 --holdings 仅查看评分时误覆盖已有实盘状态）----
    if args.no_save:
        print("\n（--no-save 模式，未写入状态文件）")
    elif args.holdings is None or session_issue:
        print("\n（本次为预览，实盘状态保持原记录）")
    else:
        save_state(res["new_state"])
        print(f"\n状态已保存: {STATE_FILE}")

    if args.holdings is None:
        rec = ",".join(list(target)[:args.top_k])
        print("提示：传入当前持仓可精确判断止损与调仓，如: "
              f"py -3.13 signal_qmt.py --holdings {rec}")


if __name__ == "__main__":
    main()
