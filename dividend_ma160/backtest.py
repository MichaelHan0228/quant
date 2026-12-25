"""真实账户记账回测引擎：T日收盘出信号 → T+1日开盘按不复权整手成交。

口径特征：
1. 真实份额 + 可用现金 + 应收未到账分红分开记账（支持精确公告发放日与 T+N 兜底）；
2. 切仓先卖非目标与超配资产，再按各目标资产独立预算分别计算 100 份整手买入，余款留现金；
3. 建仓完成后持有期间允许权重自然漂移，绝不免费每日再平衡；
4. 缺行情/停牌保护：估值沿用最后有效收盘价并告警（绝不按 0 估值）；调仓缺行情时整篮延后至行情齐备日；
5. 绩效以初始本金 1.0（建仓前一日）为起点计算，完整计入首日成本与盈亏，使用标准日收益年化夏普。
"""
import numpy as np
import pandas as pd

from data import DEFAULT_CODES, KNOWN_DIV_PAY_DATES
from strategy import Params, replay_ma_signal, target_for_state


def calc_metrics(nav_series, dates, rf_annual: float = 0.0, start_date_before=None) -> dict:
    """计算标准回测绩效指标字典（含逐年收益）。"""
    vals = np.asarray(nav_series, dtype=float)
    dts = pd.to_datetime(dates)
    if start_date_before is not None:
        base_dt = pd.Timestamp(start_date_before)
    else:
        first_dt = dts.iloc[0] if isinstance(dts, pd.Series) else dts[0]
        base_dt = first_dt - pd.Timedelta(days=1)

    s = pd.Series(
        np.concatenate([[1.0], vals]),
        index=pd.DatetimeIndex([base_dt]).append(pd.DatetimeIndex(dts)),
    )
    rets = s.pct_change().dropna()
    tot = float(s.iloc[-1] - 1.0)
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (float(s.iloc[-1]) ** (1.0 / yrs) - 1.0) if yrs > 0 else 0.0
    std_d = float(rets.std(ddof=1))
    vol = std_d * np.sqrt(242)
    rf_daily = (1.0 + rf_annual) ** (1.0 / 242.0) - 1.0
    sharpe = (float((rets - rf_daily).mean()) / std_d) * np.sqrt(242) if std_d > 0 else 0.0
    dd = s / s.cummax() - 1.0
    mdd = float(dd.min())
    mdd_end = dd.idxmin()
    mdd_start = s.loc[:mdd_end].idxmax()
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0

    # 分年度收益（以上一年末收盘净值为基期，首年以 1.0 为基期）
    yearly = {}
    nav_only = pd.Series(vals, index=pd.DatetimeIndex(dts))
    for yr, grp in nav_only.groupby(nav_only.index.year):
        prev_slice = s.loc[s.index < grp.index[0]]
        n0 = float(prev_slice.iloc[-1]) if not prev_slice.empty else 1.0
        yret = float(grp.iloc[-1] / n0 - 1.0)
        seq = np.concatenate([[n0], grp.values])
        ymdd = float((seq / np.maximum.accumulate(seq) - 1.0).min())
        yearly[str(yr)] = f"{yret:+.2%} (MDD {ymdd:.2%})"

    return {
        "区间": f"{dts[0].strftime('%Y-%m-%d')} ~ {dts[-1].strftime('%Y-%m-%d')}",
        "累计收益": f"{tot:+.2%}",
        "年化收益": f"{cagr:+.2%}",
        "年化波动": f"{vol:.2%}",
        "夏普比率": f"{sharpe:.2f}",
        "最大回撤": f"{mdd:.2%} ({mdd_start.strftime('%Y-%m-%d')}~{mdd_end.strftime('%Y-%m-%d')})",
        "卡玛比率": f"{calmar:.2f}",
        "逐年收益": yearly,
        "_raw": {
            "tot": tot, "cagr": cagr, "vol": vol, "sharpe": sharpe,
            "mdd": mdd, "calmar": calmar,
            "mdd_start": mdd_start.strftime("%Y-%m-%d"),
            "mdd_end": mdd_end.strftime("%Y-%m-%d"),
        },
    }


def run_backtest(panel: dict, params: Params, init_cash: float = 1_000_000.0,
                 start: str = None, end: str = None, rf_annual: float = 0.0) -> dict:
    """运行全区间真实账户记账回测。"""
    all_codes = [c for c in DEFAULT_CODES if c in panel]
    if params.main_code not in panel:
        raise ValueError(f"panel 缺少主标的 {params.main_code}")

    df_main = panel[params.main_code].copy()
    sig_arr, ma_arr = replay_ma_signal(
        df_main["adj_close"].values, params.ma_window, params.upper_mult
    )
    df_main["sig"] = sig_arr
    df_main["ma"] = ma_arr

    main_dates = list(df_main.index)
    if len(main_dates) <= params.ma_window:
        raise ValueError(f"{params.main_code} 历史日线不足 {params.ma_window + 1} 根")

    # 使用全策略标的的并集交易日历：即使 512890 单日停牌，债券/黄金仍正常盯市估值与分红入账
    union_dates = sorted(set().union(*(panel[c].index for c in all_codes)))
    first_valid = main_dates[params.ma_window]
    s_str = max(first_valid, start) if start else first_valid
    e_str = end if end else union_dates[-1]
    cal = [d for d in union_dates if s_str <= d <= e_str]
    if len(cal) < 2:
        raise ValueError("回测区间交易日不足")

    prev_candidates = [d for d in union_dates if d < cal[0]]
    prev_cal_dt = prev_candidates[-1]
    bench_base_px = float(df_main.loc[:prev_cal_dt, "adj_close"].iloc[-1])

    # 将主标的信号与 MA 向前填充对齐到并集日历（512890 停牌日沿用前一日有效信号）
    sig_aligned = df_main["sig"].reindex(union_dates).ffill()
    ma_aligned = df_main["ma"].reindex(union_dates).ffill()
    main_adj_close_aligned = df_main["adj_close"].reindex(union_dates).ffill()
    main_adj_open_aligned = df_main["adj_open"].reindex(union_dates)

    # 各标的起点前最后有效收盘价（用于停牌/缺数估值兜底）
    last_valid_close = {}
    for c in all_codes:
        sub = panel[c].loc[:prev_cal_dt]
        if not sub.empty:
            last_valid_close[c] = float(sub["close"].iloc[-1])

    cash = float(init_cash)
    shares = {c: 0 for c in all_codes}
    receivables = []  # [settle_key(str 'YYYY-MM-DD' or int idx), amount, code]
    total_div_received = 0.0
    cur_completed_state = None
    missing_warnings = []

    nav_list = []
    bench_list = []
    in_main_list = []
    cash_ratio_list = []
    trades = []
    switches = []

    buy_f = params.buy_cost_factor
    sell_f = params.sell_net_factor

    for i, dt in enumerate(cal):
        pdt = prev_cal_dt if i == 0 else cal[i - 1]

        # 1. 到期应收分红结转入可用现金
        still = []
        for sk, amt, code in receivables:
            settled = (dt >= sk) if isinstance(sk, str) else (i >= sk)
            if settled:
                cash += amt
                total_div_received += amt
            else:
                still.append([sk, amt, code])
        receivables = still

        # 2. 除权拆分 & 除息应收分红
        for c in all_codes:
            if dt not in panel[c].index or shares[c] <= 0:
                continue
            sr = float(panel[c].loc[dt, "split_ratio"])
            if sr != 1.0:
                shares[c] = int(round(shares[c] * sr))
            dv = float(panel[c].loc[dt, "div_cash"])
            if dv > 0.0:
                pay_str = KNOWN_DIV_PAY_DATES.get((c, dt))
                sk = pay_str if pay_str else (i + params.div_settle_days)
                receivables.append([sk, shares[c] * dv, c])

        # 3. 检查 T-1 信号，状态变化时执行切仓（缺行情整篮顺延，绝不跳过并误标完成）
        hold_main = bool(sig_aligned.loc[pdt])
        desired_state, target_w = target_for_state(hold_main, params)
        if desired_state != cur_completed_state:
            involved = [c for c in all_codes if shares[c] > 0 or target_w.get(c, 0.0) > 0]
            missing_today = [c for c in involved if dt not in panel[c].index]

            if missing_today:
                missing_warnings.append(
                    f"{dt} 调仓顺延({desired_state})：缺少 {missing_today} 行情"
                )
            else:
                raw_open = {c: float(panel[c].loc[dt, "open"]) for c in involved}
                open_mv = sum(shares[c] * raw_open[c] for c in involved if shares[c] > 0)
                open_equity = cash + open_mv

                # 先卖非目标清零与超配减持
                for c in involved:
                    if shares[c] <= 0:
                        continue
                    tw = target_w.get(c, 0.0)
                    cap_sh = 0 if tw <= 0 else int((open_equity * tw) / (100.0 * raw_open[c])) * 100
                    if shares[c] > cap_sh:
                        sell_sh = shares[c] - cap_sh
                        proceeds = sell_sh * raw_open[c] * sell_f
                        cash += proceeds
                        shares[c] = cap_sh
                        trades.append({
                            "date": dt, "action": "SELL", "code": c,
                            "shares": sell_sh, "price": round(raw_open[c], 4),
                            "amount": round(proceeds, 2), "state": desired_state,
                        })

                # 卖出落袋后，各目标资产独立按预算取整手，余款留现金
                post_sell_eq = cash + sum(shares[c] * raw_open[c] for c in involved if shares[c] > 0)
                for c, tw in target_w.items():
                    if tw <= 0:
                        continue
                    px = raw_open[c]
                    want_val = post_sell_eq * tw
                    cur_val = shares[c] * px
                    gap_val = min(cash, max(0.0, want_val - cur_val))
                    buy_sh = int(gap_val / (100.0 * px * buy_f)) * 100
                    if buy_sh >= 100:
                        spent = buy_sh * px * buy_f
                        cash -= spent
                        shares[c] += buy_sh
                        trades.append({
                            "date": dt, "action": "BUY", "code": c,
                            "shares": buy_sh, "price": round(px, 4),
                            "amount": round(spent, 2), "state": desired_state,
                        })

                cur_completed_state = desired_state
                rec_sum = sum(x[1] for x in receivables)
                eq_now = cash + rec_sum + sum(shares[c] * raw_open[c] for c in involved if shares[c] > 0)
                m_open = main_adj_open_aligned.loc[dt]
                m_open_val = float(m_open) if pd.notna(m_open) else float(main_adj_close_aligned.loc[pdt])
                switches.append({
                    "date": dt,
                    "state": desired_state,
                    "main_open": round(m_open_val, 4),
                    "prev_close": round(float(main_adj_close_aligned.loc[pdt]), 4),
                    "prev_ma": round(float(ma_aligned.loc[pdt]), 4),
                    "nav_after": round(eq_now / init_cash, 4),
                    "cash_pct": round((cash / eq_now) * 100.0, 2) if eq_now > 0 else 0.0,
                })

        # 4. 收盘估值（缺行情沿用最后有效收盘价并告警）
        close_mv = 0.0
        for c in all_codes:
            if dt in panel[c].index:
                last_valid_close[c] = float(panel[c].loc[dt, "close"])
            elif shares[c] > 0:
                missing_warnings.append(
                    f"{dt} 持仓估值缺数：{c} 沿用最后有效价 {last_valid_close.get(c, 0.0):.4f}"
                )
            if shares[c] > 0:
                if c not in last_valid_close:
                    raise RuntimeError(f"{dt} 持仓 {c} 无有效收盘价可估值")
                close_mv += shares[c] * last_valid_close[c]

        rec_sum = sum(x[1] for x in receivables)
        total_eq = cash + rec_sum + close_mv
        nav_list.append(total_eq / init_cash)
        bench_list.append(float(main_adj_close_aligned.loc[dt]) / bench_base_px)
        in_main_list.append(1 if shares[params.main_code] > 0 else 0)
        cash_ratio_list.append(cash / total_eq if total_eq > 0 else 1.0)

    idx = pd.to_datetime(cal)
    nav = pd.Series(nav_list, index=idx, name="nav")
    bench = pd.Series(bench_list, index=idx, name="bench")
    metrics = calc_metrics(nav.values, idx, rf_annual=rf_annual, start_date_before=prev_cal_dt)
    bench_metrics = calc_metrics(bench.values, idx, rf_annual=rf_annual, start_date_before=prev_cal_dt)
    metrics["切换次数"] = f"{len(switches)} 次（成交 {len(trades)} 笔）"
    metrics["红利在场率"] = f"{np.mean(in_main_list):.1%}"
    metrics["平均现金占比"] = f"{np.mean(cash_ratio_list):.1%}"
    metrics["基准(持有512890)"] = (
        f"累计 {bench_metrics['累计收益']} / 年化 {bench_metrics['年化收益']} / "
        f"夏普 {bench_metrics['夏普比率']} / 回撤 {bench_metrics['_raw']['mdd']:.2%}"
    )

    return {
        "nav": nav,
        "bench": bench,
        "trades": pd.DataFrame(trades),
        "switches": pd.DataFrame(switches),
        "metrics": metrics,
        "bench_metrics": bench_metrics,
        "start_date_before": prev_cal_dt,
        "total_div_received": total_div_received,
        "pending_div": sum(x[1] for x in receivables),
        "end_shares": dict(shares),
        "end_cash": cash,
        "missing_warnings": missing_warnings,
        "params": params,
    }
