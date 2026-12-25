"""入口（默认配置 = 512890 MA160 买 / 1.08×MA160 卖 + 空仓 70%十年国债 + 30%黄金）：
  python run.py backtest [选项]                 # 本地真实账本回测，输出 output/ 报告与图表
  python run.py backtest --defense ALL          # 一键对比 70B_30G / BOND10 / CASH 三档防守
  python run.py signal [持仓代码] [选项]         # 今日信号：MA160 位置、是否应调仓与独立整手参考

通用选项（backtest / signal 都支持）：
  --defense MODE     空仓防守模式：70B_30G(默认) / BOND10 / CASH（backtest 支持 ALL）
  --ma-window N      均线窗口（默认 160）
  --upper MULT       止盈上轨倍数（默认 1.08）
  --commission R     佣金率（默认 0.0001 万1）
  --slip R           单边滑点（默认 0.0005 万5）
  --capital RMB      资金量（backtest 默认 1,000,000；signal 默认 200,000）
  --refresh          强制从 baostock 刷新本地 data/ 缓存

示例：
  python run.py backtest
  python run.py backtest --defense ALL
  python run.py signal 512890 --capital 200000
  python run.py signal 511260:0.45,518880:0.30 --capital 30000
"""
import argparse
import sys

import pandas as pd

from backtest import run_backtest
from data import DEFAULT_CODES, ETF_POOL, load_panel
from market_data import market_now, signal_session_issue
from report import print_metrics, print_trades, save_report
from strategy import (DEFENSE_WEIGHTS_MAP, Params, plan_lot_allocation,
                      replay_ma_signal, target_for_state)


def _fmt_pct(w: float) -> str:
    pct = w * 100.0
    return f"{pct:.0f}%" if abs(pct - round(pct)) < 1e-6 else f"{pct:.1f}%"


def _parse_args(argv):
    p = argparse.ArgumentParser(prog="run.py")
    p.add_argument("cmd", nargs="?", default="backtest",
                   choices=["backtest", "signal"])
    p.add_argument("holding", nargs="?", default=None,
                   help="signal 用的当前持仓，支持 512890 或 511260:0.7,518880:0.3 或 \"\"(空仓)")
    p.add_argument("--defense", default="70B_30G",
                   choices=["70B_30G", "BOND10", "CASH", "ALL"])
    p.add_argument("--ma-window", type=int, default=160)
    p.add_argument("--upper", type=float, default=1.08)
    p.add_argument("--commission", type=float, default=0.0001)
    p.add_argument("--slip", type=float, default=0.0005)
    p.add_argument("--div-settle-days", type=int, default=1)
    p.add_argument("--capital", type=float, default=None)
    p.add_argument("--rf", type=float, default=0.0)
    p.add_argument("--start", default=None, help="回测起点 YYYY-MM-DD（默认第161根交易日）")
    p.add_argument("--end", default=None, help="回测终点 YYYY-MM-DD")
    p.add_argument("--refresh", action="store_true", help="强制刷新 data/ 缓存")
    p.add_argument("--no-save", action="store_true", help="backtest 不写出 output/ 报告文件")
    return p.parse_args(argv)


def _params_from(args, defense_mode: str) -> Params:
    return Params(
        main_code="512890",
        ma_window=args.ma_window,
        upper_mult=args.upper,
        defense_mode=defense_mode,
        commission=args.commission,
        slippage=args.slip,
        div_settle_days=args.div_settle_days,
    )


def cmd_backtest(args):
    capital = 1_000_000.0 if args.capital is None else float(args.capital)
    print("加载数据...")
    panel = load_panel(DEFAULT_CODES, refresh=args.refresh)

    if args.defense == "ALL":
        print(f"\n===== 三档防守模式对比（初始本金 {capital:,.0f} 元，佣金 {args.commission*10000:.1f}万 + 滑点 {args.slip*10000:.1f}万）=====")
        rows = []
        last_res = None
        for mode in ("70B_30G", "BOND10", "CASH"):
            res = run_backtest(
                panel, _params_from(args, mode), init_cash=capital,
                start=args.start, end=args.end, rf_annual=args.rf,
            )
            r = res["metrics"]["_raw"]
            rows.append({
                "模式": mode,
                "累计收益": f"{r['tot']:+.2%}",
                "年化": f"{r['cagr']:+.2%}",
                "波动": f"{r['vol']:.2%}",
                "标准夏普": f"{r['sharpe']:.2f}",
                "最大回撤": f"{r['mdd']:.2%}",
                "卡玛": f"{r['calmar']:.2f}",
                "切换/成交": res["metrics"]["切换次数"],
                "均现金": res["metrics"]["平均现金占比"],
            })
            last_res = res
        br = last_res["bench_metrics"]["_raw"]
        rows.append({
            "模式": "基准:持有512890",
            "累计收益": f"{br['tot']:+.2%}",
            "年化": f"{br['cagr']:+.2%}",
            "波动": f"{br['vol']:.2%}",
            "标准夏普": f"{br['sharpe']:.2f}",
            "最大回撤": f"{br['mdd']:.2%}",
            "卡玛": f"{br['calmar']:.2f}",
            "切换/成交": "1 次（成交 1 笔）",
            "均现金": "0.0%",
        })
        print(pd.DataFrame(rows).to_string(index=False))
        return

    params = _params_from(args, args.defense)
    result = run_backtest(
        panel, params, init_cash=capital,
        start=args.start, end=args.end, rf_annual=args.rf,
    )
    print_metrics(result["metrics"])
    print(f"  累计到账分红: {result['total_div_received']:,.2f} 元 | "
          f"待到账分红: {result['pending_div']:,.2f} 元 | "
          f"期末现金: {result['end_cash']:,.2f} 元")
    if result["missing_warnings"]:
        print(f"\n⚠️ 行情缺数/停牌告警 ({len(result['missing_warnings'])} 条):")
        for msg in result["missing_warnings"][:10]:
            print(f"  {msg}")
    print_trades(result["trades"])
    if not args.no_save:
        save_report(result, tag=f"backtest_{args.defense.lower()}")


def cmd_signal(args):
    defense_mode = "70B_30G" if args.defense == "ALL" else args.defense
    capital = 200_000.0 if args.capital is None else float(args.capital)
    params = _params_from(args, defense_mode)

    print("加载数据...")
    panel = load_panel(DEFAULT_CODES, refresh=args.refresh)
    last_dates = {c: panel[c].index[-1] for c in DEFAULT_CODES}
    main_df = panel[params.main_code].copy()
    main_last = last_dates[params.main_code]
    stale = [c for c, d in last_dates.items() if d != main_last]
    if stale:
        desc = ", ".join(f"{c}({last_dates[c]})" for c in stale)
        print(f"\n⚠️ 行情日期未对齐：主标的截至 {main_last}，以下标的日期不同 -> {desc}（建议加 --refresh）")

    sig_arr, ma_arr = replay_ma_signal(
        main_df["adj_close"].values, params.ma_window, params.upper_mult
    )
    hold_main = bool(sig_arr[-1])
    close_adj = float(main_df["adj_close"].iloc[-1])
    close_raw = float(main_df["close"].iloc[-1])
    ma_val = float(ma_arr[-1])
    upper_val = ma_val * params.upper_mult
    dev_pct = (close_adj / ma_val - 1.0) * 100.0

    # 状态持续天数
    start_idx = len(sig_arr) - 1
    while start_idx > params.ma_window and sig_arr[start_idx - 1] == hold_main:
        start_idx -= 1
    start_date_str = main_df.index[start_idx]
    hold_days = (pd.Timestamp(main_last) - pd.Timestamp(start_date_str)).days

    now = market_now()
    session_issue = signal_session_issue(last_dates.values(), now, signal_date=main_last)

    state_key, target = target_for_state(hold_main, params)

    # 解析传入持仓
    holdings = {}
    if args.holding is not None:
        for item in args.holding.split(","):
            item = item.strip()
            if not item:
                continue
            if ":" in item:
                c, w_str = item.split(":", 1)
                c, w = c.strip(), float(w_str.strip())
            else:
                c = item
                w = DEFENSE_WEIGHTS_MAP.get(defense_mode, {}).get(c, 1.0)
            if c not in ETF_POOL:
                print(f"\n持仓代码 {c} 不在标的池 {list(ETF_POOL)} 中")
                return
            holdings[c] = w

    print(f"\n===== {main_last} 收盘状态（{ETF_POOL[params.main_code][1]} MA{params.ma_window}/{params.upper_mult:.2f}x | 防守 {defense_mode}）=====")
    print(f"  最新收盘价 : {close_raw:.4f}（等比前复权 {close_adj:.4f}）")
    print(f"  MA{params.ma_window} 买线 : {ma_val:.4f}（偏离 {dev_pct:+.2f}%）")
    print(f"  {params.upper_mult:.2f}x 卖线 : {upper_val:.4f}（距止盈还差 {(upper_val / close_adj - 1.0) * 100.0:+.2f}%）")
    print(f"  当前信号   : {'【满仓红利低波】' if hold_main else f'【空仓红利 → 防守 {defense_mode}】'}（自 {start_date_str} 起持续 {hold_days} 自然日）")

    raw_prices = {c: float(panel[c]["close"].iloc[-1]) for c in DEFAULT_CODES}
    print(f"\n--- 独立整手参考（总资金 {capital:,.0f} 元，余款留现金）---")
    if not target:
        print("  目标持仓: 100.0% 现金")
    else:
        alloc, rem_cash = plan_lot_allocation(capital, target, raw_prices, params.buy_cost_factor)
        for code, info in alloc.items():
            dt_tag = f"@{last_dates[code]}" + ("⚠️旧价" if last_dates[code] != main_last else "")
            warn = " ⚠️ 不足1手,留现金" if info["shares"] < 100 else ""
            print(
                f"  {code}({ETF_POOL[code][1]}) | 目标 {_fmt_pct(info['target_w'])} -> "
                f"实际 {_fmt_pct(info['actual_w'])} | 现价 {info['price']:.3f}({dt_tag}) | "
                f"建议 {info['shares']} 份 | 约 {info['est_mv']:,.0f} 元{warn}"
            )
        print(f"  留存现金（含取整余款与预留费）: {rem_cash:,.0f} 元 ({rem_cash / capital:.1%})")

    if hold_main and defense_mode != "CASH":
        alloc_d, rem_d = plan_lot_allocation(
            capital, params.defense_weights, raw_prices, params.buy_cost_factor
        )
        print(f"\n--- 预演：若触发止盈切入 {defense_mode} 时的独立整手配比（按 {capital:,.0f} 元）---")
        for code, info in alloc_d.items():
            dt_tag = f"@{last_dates[code]}" + ("⚠️旧价" if last_dates[code] != main_last else "")
            warn = " ⚠️ 不足1手" if info["shares"] < 100 else ""
            print(
                f"  {code}({ETF_POOL[code][1]}) | 目标 {_fmt_pct(info['target_w'])} -> "
                f"实际 {_fmt_pct(info['actual_w'])} | 现价 {info['price']:.3f}({dt_tag}) | "
                f"建议 {info['shares']} 份 | 约 {info['est_mv']:,.0f} 元{warn}"
            )
        print(f"  预计留存现金: {rem_d:,.0f} 元 ({rem_d / capital:.1%})")

    def _fmt(h):
        if not h:
            return "空仓(100%现金)"
        body = ",".join(f"{c}({ETF_POOL[c][1]})x{_fmt_pct(w)}" for c, w in h.items())
        cash = max(0.0, 1.0 - sum(h.values()))
        return f"{body}（现金 {_fmt_pct(cash)}）" if cash > 1e-4 else body

    if args.holding is not None:
        print(f"\n信号：当前持仓 [{_fmt(holdings)}] → 目标配比 [{_fmt(target)}]")
        if session_issue:
            print(f"      {session_issue}，本次仅预览。")
        elif set(holdings) == set(target) and (
            len(target) != 1 or abs(sum(holdings.values()) - 1.0) < 0.05
        ):
            print("      当前持仓成分与目标一致，无需调仓（允许权重自然漂移，买不起整手的余款留现金）")
        else:
            # 仅展示切仓方向，具体精确净买卖份数请以独立整手参考表或 signal_qmt.py --shares 为准
            exits = [c for c in holdings if c not in target]
            trims = [c for c in holdings if c in target and target[c] < holdings[c] - 0.05]
            adds = [c for c in target if c not in holdings or target[c] > holdings.get(c, 0.0) + 0.05]
            for c in exits:
                print(f"      1) 先清仓卖出 {c}({ETF_POOL[c][1]})")
            for c in trims:
                print(f"      1) 先减仓卖出 {c}({ETF_POOL[c][1]}) 至目标配比 {_fmt_pct(target[c])}")
            for c in adds:
                act = "买入" if c not in holdings else "按上方整手表核对补仓"
                print(f"      2) 待卖出成交后再{act} {c}({ETF_POOL[c][1]})（目标配比 {_fmt_pct(target[c])}，以整手目标份数为准）")
        print("提示：run.py signal 仅作本地预览；实盘按份数精确跟踪与成交确认请用 python signal_qmt.py --shares ... --cash ...")
    else:
        print('提示：传入当前实际持仓可预览切仓方向，例如: python run.py signal "" --capital 200000（空仓）')


if __name__ == "__main__":
    args = _parse_args(sys.argv[1:])
    if args.cmd == "backtest":
        cmd_backtest(args)
    elif args.cmd == "signal":
        cmd_signal(args)
