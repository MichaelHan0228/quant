"""入口（默认配置 = 6池 Top2等权 + 止损13% + 浮盈收紧20%→8% + 波动率目标20% + 阈值1.5 + 窗口25）：
  python run.py backtest [选项]            # 回测（2019至今），输出报告
  python run.py sweep                      # 参数遍历（固定网格）
  python run.py signal [持仓代码] [选项]    # 今日信号：评分排名 + 是否应调仓

通用选项（backtest / signal 都支持）：
  --top-k N          持仓评分前 N 名等权（默认 2）
  --cash-rule RULE   none(默认) / score / ma / ma_strict
  --ma-n N           cash-rule 含 ma 时的均线窗口（默认 25）
  --stop PCT         固定移动止损比例（默认 0.13，0=关闭；只卖破位标的，不连坐）
  --profit-lock A,B  浮盈收紧止损（默认 0.20,0.08：峰值浮盈≥20%后止损线收紧为8%）
  --platform MODE    平台止损（默认 none；swing/prevhigh/volprofile 三方案实验后均弃用）
  --atr MULT         ATR止损倍数：峰值-MULT×ATR(14)（默认 0 关闭；k=1 建议 3.0）
  --atr-n N          ATR 窗口（默认 14）
  --threshold T      调仓阈值（默认 1.5）
  --weights A,B,C    三因子权重（默认 0.3,0.3,0.4；4个值时追加量能因子）
  --window N         三因子统一窗口（默认 25）
  --codes C1,C2,...  标的池（默认 512890,159949,513100,518880,159985,511260）

示例：
  python run.py backtest                          # 默认最优配置
  python run.py backtest --top-k 1 --stop 0 --atr 3.0 --codes 512890,159949,513100,518880
                                                   # k=1 进攻型配置（原版4池+3xATR）
  python run.py signal 512890,511260              # 传入当前持仓看今日信号（支持逗号多持仓）
"""
import argparse
import sys

import numpy as np
import pandas as pd

from backtest import _target_weights, run_backtest
from data import ETF_POOL, load_panel
from factors import Params, composite_scores, factor_matrices
from market_data import market_now, signal_session_issue
from premium_data import MAX_AGE, QDII_CODES, premium_blocks, premium_history
from report import print_metrics, print_trades, save_report
from sweep import run_sweep


def _parse_args(argv):
    p = argparse.ArgumentParser(prog="run.py")
    p.add_argument("cmd", nargs="?", default="backtest",
                   choices=["backtest", "sweep", "signal"])
    p.add_argument("holding", nargs="?", default=None,
                   help="signal 用的当前持仓代码，支持逗号分隔如 512890,511260 或 512890:0.375,511260:0.375")
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--cash-rule", default="none",
                   choices=["none", "score", "ma", "ma_strict"])
    p.add_argument("--ma-n", type=int, default=25)
    p.add_argument("--stop", type=float, default=0.13)
    p.add_argument("--atr", type=float, default=0.0)
    p.add_argument("--atr-n", type=int, default=14)
    p.add_argument("--threshold", type=float, default=1.5)
    p.add_argument("--threshold-exit", type=float, default=None,
                   help="换出阈值（宜低于换入；不传则与 --threshold 相同走原版逻辑）")
    p.add_argument("--vol-wt", type=int, default=0,
                   help="逆波动率加权窗口（如 25；0=关闭，等权）")
    p.add_argument("--stop-cd", type=int, default=5,
                   help="止损后冷却交易日数（默认 5）")
    p.add_argument("--weight-mode", default="equal", choices=["equal", "score"],
                   help="equal=等权(默认) / score=换仓时按分数定权重，之后漂移")
    p.add_argument("--vol-smooth", type=int, default=0,
                   help="波动率EMA平滑半衰期(交易日)，如 10；0=不平滑")
    p.add_argument("--reb-band", type=float, default=0.0,
                   help="再平衡带（如 0.05：权重偏离≤5pp不交易）；0=关闭")
    p.add_argument("--weights", default="0.3,0.3,0.4",
                   help="因子权重：3个值=乖离/斜率/效率；4个值=追加量能(如 0.25,0.25,0.3,0.2)")
    p.add_argument("--mom-vol-pen", type=float, default=0.0,
                   help="低波惩罚系数：总分 - pen×z(25日波动率)，如 0.3（默认 0 关闭）")
    p.add_argument("--profit-lock", default="0.20,0.08",
                   help="浮盈收紧止损 '触发收益,收紧止损'（默认 0.20,0.08；0,0=关闭）")
    p.add_argument("--platform", default="none",
                   choices=["none", "swing", "prevhigh", "volprofile"],
                   help="平台止损：swing=波段锚定箱体/prevhigh=前高/volprofile=筹码分布（实验后均弃用，默认 none）")
    p.add_argument("--platform-q", type=float, default=0.5,
                   help="swing 箱体内止损位置：0=箱底 0.5=中部 1=箱顶")
    p.add_argument("--vol-target", type=float, default=0.20,
                   help="组合年化目标波动率（默认 0.20），超出按0.25步进降仓留现金；0=关闭")
    p.add_argument("--vol-target-n", type=int, default=20,
                   help="波动率回望窗口（默认 20 个交易日）")
    p.add_argument("--premium-limit", type=float, default=0.0,
                   help="QDII 溢价率上限（如 0.03），超限禁新买；需先跑 fetch_premium.py")
    p.add_argument("--premium", default="",
                   help="signal 手动覆盖当日溢价率，如 513100:0.045（优先于 data/{code}_premium.csv）")
    p.add_argument("--commission", type=float, default=0.0001,
                   help="单边综合成本（佣金+滑点，默认万1；滑点敏感性测试调它）")
    p.add_argument("--window", type=int, default=25)
    p.add_argument("--codes", default="512890,159949,513100,518880,159985,511260",
                   help="逗号分隔标的池，默认6只跨资产池（含十年国债）")
    p.add_argument("--start", default="2019-01-01",
                   help="回测起点（动态池：标的未上市则当年不参与轮动）")
    return p.parse_args(argv)


def _params_from(args) -> Params:
    weights = tuple(float(x) for x in args.weights.split(","))
    assert len(weights) in (3, 4), "--weights 需要3或4个值，如 0.3,0.3,0.4 或 0.25,0.25,0.3,0.2"
    profit_trigger, profit_stop = 0.0, 0.08
    if args.profit_lock:
        profit_trigger, profit_stop = (float(x) for x in args.profit_lock.split(","))
    return Params.with_window(
        args.window, weights=weights, threshold=args.threshold,
        top_k=args.top_k, cash_rule=args.cash_rule, ma_n=args.ma_n,
        stop_pct=args.stop, atr_mult=args.atr, atr_n=args.atr_n,
        stop_sell_all=False, threshold_exit=args.threshold_exit,
        vol_n=args.vol_wt, stop_cd=args.stop_cd,
        weight_mode=args.weight_mode, vol_smooth=args.vol_smooth,
        reb_band=args.reb_band, mom_vol_pen=args.mom_vol_pen,
        profit_trigger=profit_trigger, profit_stop=profit_stop,
        platform_mode=args.platform, platform_q=args.platform_q,
        vol_target=args.vol_target, vol_target_n=args.vol_target_n,
        premium_limit=args.premium_limit, commission=args.commission)


def _panel_and_scores(params: Params, codes: list = None):
    panel = load_panel(codes)
    union = None
    for df in panel.values():
        union = df.index if union is None else union.union(df.index)
    dates = union.sort_values()
    fm = factor_matrices(panel, dates, params)
    return panel, dates, composite_scores(fm, params.weights,
                                          vol_pen=params.mom_vol_pen)


def cmd_backtest(args):
    params = _params_from(args)
    codes = args.codes.split(",") if args.codes else None
    print("加载数据...")
    panel, dates, scores = _panel_and_scores(params, codes)
    print("因子计算完成，开始回测...")
    result = run_backtest(scores, panel, params, start=args.start)
    if params.premium_limit > 0:
        print("历史溢价优先使用已知时点，首次回填记录按净值归属日后第 2 个交易日收盘估算。")
        for code in sorted(set(panel) & QDII_CODES):
            known = result["premium_coverage"][code]
            print(f"{code} 有效溢价覆盖 {known}/{len(result['nav'])} 日，缺数日禁新开仓")
    print_metrics(result["metrics"])
    print_trades(result["trades"])
    save_report(result)


def _fmt_pct(w: float) -> str:
    pct = w * 100
    return f"{pct:.0f}%" if abs(pct - round(pct)) < 1e-6 else f"{pct:.1f}%"


def cmd_signal(args):
    params = _params_from(args)
    holding = args.holding
    codes = args.codes.split(",") if args.codes else None
    print("加载数据...")
    panel, dates, scores = _panel_and_scores(params, codes)
    last_dates = {c: panel[c].index[-1] for c in panel}
    common_last, max_last = min(last_dates.values()), max(last_dates.values())
    if max_last > common_last:
        behind = [c for c, dt in last_dates.items() if dt < max_last]
        print(f"⚠️ 数据日期未对齐（{','.join(behind)} 截至 {common_last}，"
              f"其余已至 {max_last}），已对齐至共同最新交易日 {common_last}")
        panel = {c: df.loc[:common_last] for c, df in panel.items()}
        dates = dates[dates <= common_last]
        scores = scores.loc[:common_last]
    valid_rows = scores[scores.notna().sum(axis=1) >= 2]
    last = valid_rows.iloc[-1].dropna()
    date = valid_rows.index[-1]
    now = market_now()
    session_issue = signal_session_issue(last_dates.values(), now, score_date=date)

    # 解析持仓（支持逗号分隔多持仓及可选权重 '512890:0.375,511260:0.375'）
    holdings = {}
    if holding:
        for item in holding.split(","):
            item = item.strip()
            if not item:
                continue
            if ":" in item:
                c, w_str = item.split(":", 1)
                c, w = c.strip(), float(w_str.strip())
            else:
                c, w = item, 1.0 / params.top_k
            if c not in last.index:
                print(f"\n持仓代码 {c} 不在标的池 {list(last.index)} 中")
                return
            holdings[c] = w

    # QDII 溢价过滤（对齐 backtest.py）
    no_buy = set()
    prem_info = {}
    if params.premium_limit > 0:
        premium, recent = premium_history(last.index, dates[dates <= date], decision_at=now)
        prem_values = premium.iloc[-1].copy()
        prem_info = {c: (p_date, val) for c, (p_date, val, _) in recent.items()}
        if args.premium:
            for item in args.premium.split(","):
                item = item.strip()
                if not item:
                    continue
                c, val = item.split(":", 1)
                c = c.strip()
                if c in last.index:
                    val = float(val.strip())
                    if not np.isfinite(val):
                        raise ValueError(f"{c} 的手动溢价率无效")
                    prem_info[c] = ("manual", val)
                    prem_values[c] = val
        no_buy = premium_blocks(prem_values, params.premium_limit)
        for c in set(last.index) & QDII_CODES:
            if pd.isna(prem_values[c]):
                lag = recent[c][2] if c in recent else None
                detail = f"滞后 {lag} 个交易日（上限 {MAX_AGE}）" if lag is not None else "缺少可用数据"
                print(f"⚠️ 溢价提醒: {c} {detail}，新开仓待确认")

    statuses = []
    for c in last.index:
        tags = []
        if c in holdings:
            tags.append("持仓")
        if c in no_buy:
            tags.append("溢价禁买")
        statuses.append("/".join(tags))

    table = pd.DataFrame({
        "代码": last.index,
        "名称": [ETF_POOL[c][1] for c in last.index],
        "总分": last.values.round(3),
        "最新收盘": [float(panel[c]["close"].loc[:date].iloc[-1]) for c in last.index],
        "溢价率": [f"{prem_info[c][1]:+.2%}" if c in prem_info else "-" for c in last.index],
        "状态": statuses,
    }).sort_values("总分", ascending=False)
    print(f"\n===== {date} 收盘评分 =====")
    print(table.to_string(index=False))

    # 与回测引擎同一套逻辑：_target_weights（含过滤/阈值/top_k/溢价禁买）
    ma_row = {}
    if params.cash_rule in ("ma", "ma_strict"):
        panel_close = pd.DataFrame(
            {c: df["close"] for c, df in panel.items()}).reindex(scores.index)
        ma_ok = panel_close > panel_close.rolling(params.ma_n, min_periods=1).mean()
        ma_row = {c: bool(ma_ok.at[date, c]) for c in last.index}
    target = _target_weights(last, holdings, ma_row, params, no_buy=no_buy)

    # 组合波动率目标（与 backtest.py 完全同口径）
    if params.vol_target > 0 and target:
        bt = run_backtest(scores, panel, params, start=args.start)
        nav_prev = bt["nav"].iloc[:-1]
        ex = 1.0
        realized = None
        if len(nav_prev) > params.vol_target_n:
            r = nav_prev.pct_change().dropna().iloc[-params.vol_target_n:]
            realized = float(r.std()) * np.sqrt(252)
            if realized > 0:
                ex = min(1.0, params.vol_target / realized)
        ex = round(ex * 4) / 4.0
        target = {c: w * ex for c, w in target.items()}
        if realized is None:
            print(f"\n波动率目标({params.vol_target:.0%}/{params.vol_target_n}日): "
                  f"历史样本不足，维持满仓 100%")
        elif ex < 1.0:
            print(f"\n⚠️ 波动率目标({params.vol_target:.0%}/{params.vol_target_n}日): "
                  f"策略近{params.vol_target_n}日年化波动 {realized:.1%} > {params.vol_target:.0%} "
                  f"→ 目标总仓位降档至 {_fmt_pct(ex)}（现金 {_fmt_pct(1 - ex)}）")
        else:
            print(f"\n波动率目标({params.vol_target:.0%}/{params.vol_target_n}日): "
                  f"策略近{params.vol_target_n}日年化波动 {realized:.1%} ≤ {params.vol_target:.0%} "
                  f"→ 维持目标总仓位 100%")

    def _fmt(h):
        if not h:
            return "空仓"
        body = ",".join(f"{c}({ETF_POOL[c][1]})x{_fmt_pct(w)}" for c, w in h.items())
        cash = 1.0 - sum(h.values())
        return f"{body}（现金 {_fmt_pct(cash)}）" if cash > 1e-4 else body

    print(f"\n信号：当前持仓 [{_fmt(holdings)}] → 目标持仓 [{_fmt(target)}]")
    same_names = bool(holdings) and set(target) == set(holdings)
    same_tier = abs(sum(target.values()) - sum(holdings.values())) < 0.05
    if session_issue:
        print(f"      {session_issue}，本次仅预览。")
    elif same_names and same_tier:
        print("      无需调仓（成分与总仓位档位未变，允许持仓权重自然漂移）")
    else:
        diff = [c for c in sorted(set(target) | set(holdings))
                if abs(target.get(c, 0) - holdings.get(c, 0)) > 1e-4]
        if not diff:
            print("      无需调仓")
        else:
            for c in diff:
                old, new = holdings.get(c, 0.0), target.get(c, 0.0)
                action = "买入/加仓" if new > old else ("卖出/清仓" if new == 0 else "减仓")
                print(f"      {action} {c}({ETF_POOL[c][1]}) 仓位 {_fmt_pct(old)}→{_fmt_pct(new)}")
    if not holding:
        rec = ",".join(list(target)[:params.top_k])
        print(f"\n提示：传入当前持仓代码可精确判断调仓，如: python run.py signal {rec}")
    else:
        print("提示：run.py signal 不记录持仓止损峰值/冷却状态；实盘每日跟踪请用 signal_qmt.py")


if __name__ == "__main__":
    args = _parse_args(sys.argv[1:])
    if args.cmd == "backtest":
        cmd_backtest(args)
    elif args.cmd == "sweep":
        run_sweep()
    elif args.cmd == "signal":
        cmd_signal(args)
