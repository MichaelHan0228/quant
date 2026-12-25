# -*- coding: utf-8 -*-
"""红利低波 MA160 + 防守资产切换 —— 实盘信号工具 (MiniQMT 版，对齐 etf_rotation 风格)

策略逻辑与 run.py / backtest.py 完全对齐：
  - 主标的 512890（红利低波 ETF），基于等比前复权日线（dividend_type="front_ratio"）自 20190118 回放 MA160 滞回带：
      * 空仓红利时，收盘价 <= MA160 -> 一次性满仓买入 512890
      * 持仓红利时，收盘价 >= 1.08 * MA160 -> 卖出 512890，切入防守资产
      * 缓冲带内（MA160 < 收盘价 < 1.08 * MA160）维持原状态不变
  - 空仓防守模式（--defense 切换）：
      * 70B_30G（默认）：70% 十年国债(511260) + 30% 黄金(518880)
      * BOND10         ：100% 十年国债(511260)
      * CASH           ：100% 现金
  - 按最新报价、实际份数与实际可用资金精确核算可执行整手指令：
      * 正式跟踪与成交确认统一使用 --shares 与 --cash（--holdings 仅用于快速预览，不落盘、不确认成交）；
      * 所有买单严格按最新报价与卖出后实际可用现金核算 100 份整手，绝不超可用资金、绝不出 50 份非整手指令；
      * 独立整手余款留现金（绝不把国债买不了整手的余款塞给黄金）；
      * --confirm-fill 双向核对卖出与买入（非目标清零、超配减持到位、目标买入缺口 < 100 份），任一方向未达标均保留原计划（原 plan_id/created_date 不变）并继续提示缺口；
      * 计划完成后持有期间允许权重自然漂移，避免留存现金在资产下跌时误触发补单。

⚠️ 运行环境: 需先打开并登录 MiniQMT（本机 Python 3.10 已安装 xtquant，可直接用 python；若用 3.13 环境则换 py -3.13）：
    python signal_qmt.py --capital 200000                                           # 仅预览（不覆盖 state_qmt.json）
    python signal_qmt.py --shares "" --cash 200000                                  # 空仓首次启动
    python signal_qmt.py --shares 512890:160000 --cash 1200                         # 每日收盘跟踪并保存状态
    python signal_qmt.py --shares 511260:100,518880:1200 --cash 7544 --confirm-fill # 双向核对成交确认
"""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from market_data import (MARKET_TZ, completed_through, market_now, qmt_dates,
                         signal_session_issue)
from strategy import (DEFENSE_WEIGHTS_MAP, Params, plan_lot_allocation,
                      replay_ma_signal, target_for_state)

BASE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(BASE, "state_qmt.json")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ETF_POOL = {
    "512890": "红利低波ETF",
    "511260": "十年国债ETF",
    "518880": "黄金ETF",
}
DEFAULT_CODES = list(ETF_POOL)
HISTORY_START = "20190118"


def _fmt_pct(w: float) -> str:
    pct = w * 100.0
    return f"{pct:.0f}%" if abs(pct - round(pct)) < 1e-6 else f"{pct:.1f}%"


def _qmt_code(code: str) -> str:
    return f"{code}.SH" if code.startswith("5") else f"{code}.SZ"


def parse_shares(spec: str) -> dict:
    """解析 --shares：如 '512890:160000' 或 '511260:100,518880:1200' 或 ''(空仓)。"""
    out = {}
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"--shares 格式应为 代码:份数（如 512890:10000），收到: {item}")
        c, sh_str = item.split(":", 1)
        c = c.strip()
        if c not in ETF_POOL:
            raise ValueError(f"持仓代码 {c} 不在策略资产池 {list(ETF_POOL)} 中")
        sh = int(sh_str.strip())
        if sh < 0:
            raise ValueError(f"{c} 的持仓份数不能为负: {sh}")
        if sh > 0:
            out[c] = sh
    return out


def parse_holdings(spec: str, fallback_weights: dict = None) -> tuple:
    """仅用于预览模式的 --holdings 权重解析。"""
    fallback_weights = fallback_weights or {}
    codes, weights = [], {}
    if not spec:
        return codes, weights
    items = [x.strip() for x in spec.split(",") if x.strip()]
    for item in items:
        if ":" in item:
            c, w = item.split(":", 1)
            c, w = c.strip(), float(w.strip())
        else:
            c = item
            if c in fallback_weights:
                w = float(fallback_weights[c])
            elif c == "512890":
                w = 1.0
            elif set(items) == {"511260", "518880"}:
                w = DEFENSE_WEIGHTS_MAP["70B_30G"][c]
            else:
                w = 1.0 / len(items)
        if c not in ETF_POOL:
            raise ValueError(f"持仓代码 {c} 不在策略资产池 {list(ETF_POOL)} 中")
        if not np.isfinite(w) or w <= 0:
            raise ValueError(f"{c} 的持仓权重无效: {w}")
        if c not in codes:
            codes.append(c)
        weights[c] = w
    if sum(weights.values()) > 1.0 + 1e-6:
        raise ValueError(f"当前持仓权重之和超过 100%: {weights}")
    return codes, weights


# ---------------------------------------------------------------- MiniQMT 数据

def fetch_panel(codes: list = None, start: str = HISTORY_START) -> dict:
    """从本地 MiniQMT 拉取全历史等比前复权日线（front_ratio）+ 不复权收盘价（none）。"""
    from xtquant import xtdata

    try:
        xtdata.enable_hello = False
    except Exception:
        pass

    codes = list(codes or DEFAULT_CODES)
    now = market_now()
    cutoff = completed_through(now)
    end = cutoff.replace("-", "")
    panel = {}

    for code in codes:
        qc = _qmt_code(code)
        xtdata.download_history_data(qc, period="1d", start_time=start, end_time=end)
        d_front = xtdata.get_market_data_ex(
            [], [qc], period="1d", start_time=start, end_time=end,
            dividend_type="front_ratio", fill_data=False,
        )
        d_raw = xtdata.get_market_data_ex(
            [], [qc], period="1d", start_time=start, end_time=end,
            dividend_type="none", fill_data=False,
        )
        df_f = d_front[qc]
        df_r = d_raw[qc]
        if df_f.empty or df_r.empty:
            raise RuntimeError(f"{qc} 无数据，请确认 MiniQMT 已打开并登录")

        dates_f = qmt_dates(df_f.index)
        out = pd.DataFrame({
            "date": dates_f,
            "open": df_f["open"].astype(float).values,
            "close": df_f["close"].astype(float).values,
            "high": df_f["high"].astype(float).values,
            "low": df_f["low"].astype(float).values,
            "volume": df_f["volume"].astype(float).values,
        })
        raw_series = pd.Series(df_r["close"].astype(float).values, index=qmt_dates(df_r.index))
        raw_series = raw_series[~raw_series.index.duplicated(keep="last")]
        out["raw_close"] = out["date"].map(raw_series).astype(float)

        out = out[
            (out["date"] <= pd.Timestamp(cutoff))
            & out[["open", "close", "high", "low", "volume", "raw_close"]].gt(0).all(axis=1)
        ]
        out = out.drop_duplicates("date").sort_values("date").set_index("date")
        if out.empty:
            raise RuntimeError(f"{qc} 没有已收盘且有成交的日线")
        panel[code] = out
        print(f"  {ETF_POOL.get(code, code)}({qc}): "
              f"{out.index[0].date()} ~ {out.index[-1].date()}, {len(out)} 根")
    return panel


# ---------------------------------------------------------------- 状态持久化（原子写入 + 旧版兼容）

def normalize_pending(raw_pending, fallback_date: str = "") -> dict | None:
    """兼容旧版 v2 state_qmt.json（自动补齐缺失的 created_date 与 plan_id）。"""
    if not isinstance(raw_pending, dict):
        return None
    p = dict(raw_pending)
    created = p.get("created_date") or p.get("date") or fallback_date
    skey = p.get("state_key", "")
    if not p.get("created_date"):
        p["created_date"] = created
    if not p.get("date"):
        p["date"] = created
    if not p.get("plan_id"):
        p["plan_id"] = f"{created}:{skey}"
    if "target_weights" not in p and "target" in p:
        p["target_weights"] = dict(p["target"])
    return p


def load_state(path: str = STATE_FILE) -> dict:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            if data.get("pending"):
                data["pending"] = normalize_pending(data["pending"], data.get("last_date", ""))
            return data
    return {}


def save_state(state: dict, path: str = STATE_FILE):
    p = Path(path)
    with NamedTemporaryFile(dir=p.parent, delete=False, suffix=".tmp") as tmp:
        temp_path = Path(tmp.name)
    try:
        temp_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(p)
    finally:
        temp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------- 实时资金可执行整手规划

def _infer_state_key_from_holdings(hold_codes: set, defense_mode: str) -> str:
    if not hold_codes:
        return "DEF:CASH"
    if hold_codes == {"512890"}:
        return "MAIN"
    if hold_codes == {"511260", "518880"}:
        return "DEF:70B_30G"
    if hold_codes == {"511260"}:
        return "DEF:BOND10" if defense_mode == "BOND10" else "DEF:PARTIAL_BOND"
    return "CUSTOM"


def plan_executable_share_trades(cur_shares: dict, cur_cash: float,
                                 target_weights: dict, raw_prices: dict,
                                 params: Params,
                                 planned_shares: dict = None) -> dict:
    """按最新报价与真实持仓/可用现金核算严格可执行的整手调仓方案：

    - 若传入了原计划锁定的 planned_shares（同一未完成计划中）：
      1) 卖出方向：非目标资产清零；超配目标资产以 planned_shares[c] 为上限减持整手；
      2) 买入方向：仅对原计划尚未买齐的部分（planned_shares[c] - after_sell[c] > 0）按最新报价与
         卖出后实际可用现金截断为可执行整手！
         这样：① 原计划已买齐（如 3 万买齐 100 债+1200 金）即使黄金跌 15% 也绝不触发额外补仓；
               ② 原计划未买齐但标的涨价，买单自动受实际可用现金截断，绝不超资金、绝不出非整手。
    - 若未传入 planned_shares（新启动计划或旧版无目标份数计划）：
      按最新总资产 × 目标权重独立计算目标整手，余款留现金。
    """
    all_codes = sorted(set(cur_shares) | set(target_weights) | set(planned_shares or {}))
    buy_f = params.buy_cost_factor
    sell_f = params.sell_net_factor

    cur_mv = sum(int(cur_shares.get(c, 0)) * float(raw_prices[c]) for c in all_codes)
    total_eq = float(cur_cash) + cur_mv

    after_sell = {c: int(cur_shares.get(c, 0)) for c in all_codes}
    sells = []
    proceeds_est = 0.0

    # Step 1: 卖出非目标资产 & 减持超配目标资产
    for c in all_codes:
        have = after_sell[c]
        if have <= 0:
            continue
        px = float(raw_prices[c])
        tw = float(target_weights.get(c, 0.0))
        if tw <= 0:
            after_sell[c] = 0
            proceeds_est += have * px * sell_f
            sells.append(("SELL", c, have, 0, -have))
        else:
            if planned_shares is not None and c in planned_shares:
                cap_sh = int(planned_shares[c])
            else:
                cap_sh = int((total_eq * tw) / (100.0 * px)) * 100
            excess = have - cap_sh
            sell_lots = (excess // 100) * 100
            if sell_lots >= 100:
                after_sell[c] = have - sell_lots
                proceeds_est += sell_lots * px * sell_f
                sells.append(("SELL", c, have, after_sell[c], -sell_lots))

    # 卖出后的预计总资产与可用现金
    avail_cash = float(cur_cash) + proceeds_est
    post_sell_eq = avail_cash + sum(after_sell[c] * float(raw_prices[c]) for c in all_codes)

    # Step 2: 计算各目标资产的可执行整手买单，严格不超过 avail_cash
    raw_buy_plan = {}
    est_buy_cost = {}
    for c, tw in target_weights.items():
        if tw <= 0:
            continue
        px = float(raw_prices[c])
        have_after = after_sell.get(c, 0)
        if planned_shares is not None and c in planned_shares:
            # 先核对原计划已发出的份数：已买齐(<=0)绝不因价格下跌触发额外补仓！
            raw_gap = max(0, int(planned_shares[c]) - have_after)
            add_sh = (raw_gap // 100) * 100
        else:
            want_val = post_sell_eq * tw
            cur_val = have_after * px
            gap_val = max(0.0, want_val - cur_val)
            add_sh = int(gap_val / (100.0 * px * buy_f)) * 100
        raw_buy_plan[c] = add_sh
        est_buy_cost[c] = add_sh * px * buy_f

    # 资金硬约束分配：先等比基线，再对剩余现金按目标权重优先级贪心补足整手，
    # 彻底避免「债金各差 1 手、现金 13,800 足够买 1 手国债却在等比缩减后两笔全被取整成 0」的缺陷！
    total_buy_need = sum(est_buy_cost.values())
    alloc_add = dict(raw_buy_plan)
    if total_buy_need > avail_cash and total_buy_need > 0:
        scale = avail_cash / total_buy_need
        for c in list(alloc_add):
            px = float(raw_prices[c])
            alloc_add[c] = int((est_buy_cost[c] * scale) / (100.0 * px * buy_f)) * 100

    final_shares = dict(after_sell)
    rem_cash = avail_cash
    bought_map = {}

    # 第一轮：按目标权重降序、单价降序先执行基线整手分配
    order_priority = sorted(
        alloc_add.keys(),
        key=lambda k: (-float(target_weights.get(k, 0.0)), -float(raw_prices[k])),
    )
    for c in order_priority:
        px = float(raw_prices[c])
        want_add = alloc_add[c]
        max_afford = int(rem_cash / (100.0 * px * buy_f)) * 100
        add_sh = min(want_add, max_afford)
        bought_map[c] = add_sh
        if add_sh >= 100:
            rem_cash = max(0.0, rem_cash - add_sh * px * buy_f)

    # 第二轮：若因等比向下取整仍有剩余现金且买得起未满足缺口标的的至少 1 手，按权重优先级贪心回填整手
    for c in order_priority:
        px = float(raw_prices[c])
        still_need = max(0, raw_buy_plan[c] - bought_map.get(c, 0))
        if still_need < 100:
            continue
        max_more = int(rem_cash / (100.0 * px * buy_f)) * 100
        more_sh = min((still_need // 100) * 100, max_more)
        if more_sh >= 100:
            bought_map[c] = bought_map.get(c, 0) + more_sh
            rem_cash = max(0.0, rem_cash - more_sh * px * buy_f)

    buys = []
    funding_shortfalls = {}
    for c in sorted(raw_buy_plan):
        add_sh = bought_map.get(c, 0)
        if add_sh >= 100:
            final_shares[c] = after_sell.get(c, 0) + add_sh
            buys.append(("BUY", c, int(cur_shares.get(c, 0)), final_shares[c], add_sh))
        unmet = raw_buy_plan[c] - add_sh
        if unmet >= 100:
            funding_shortfalls[c] = unmet

    sells.sort(key=lambda x: x[1])
    buys.sort(key=lambda x: x[1])
    exec_actions = sells + buys

    lot_alloc = {}
    for c, tw in target_weights.items():
        if tw <= 0:
            continue
        px = float(raw_prices[c])
        sh = int(final_shares.get(c, 0))
        mv = sh * px
        lot_alloc[c] = {
            "target_w": tw,
            "price": px,
            "shares": sh,
            "est_mv": mv,
            "actual_w": mv / post_sell_eq if post_sell_eq > 0 else 0.0,
        }

    return {
        "total_eq": post_sell_eq,
        "avail_cash_after_sell": avail_cash,
        "rem_cash": rem_cash,
        "target_shares": {c: int(final_shares.get(c, 0)) for c in target_weights if target_weights[c] > 0},
        "full_final_shares": final_shares,
        "exec_actions": exec_actions,
        "funding_shortfalls": funding_shortfalls,
        "lot_alloc": lot_alloc,
    }


# ---------------------------------------------------------------- 核心评估函数（可离线单测）

def evaluate_signal(panel: dict, state: dict, params: Params,
                    holdings_spec: str = None,
                    shares_spec: str = None,
                    cash: float = None,
                    capital: float = None,
                    decision_at=None,
                    confirm_fill: bool = False) -> dict:
    """执行完整的 QMT 实盘信号评估，返回结构化结果与更新后的 state_qmt。"""
    if shares_spec is not None and holdings_spec is not None:
        raise ValueError("--shares 与 --holdings 请二选一（正式跟踪与确认成交请用 --shares + --cash）")
    if confirm_fill and holdings_spec is not None:
        raise ValueError("--holdings 权重模式仅用于预览，确认成交请改用 --shares 与 --cash 按实际份数双向核对")

    codes = list(DEFAULT_CODES)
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
        behind = [f"{c}({last_dates[c].date()})" for c in codes if last_dates[c] < max_last]
        date_warning = (
            f"行情日期未对齐（{', '.join(behind)} 落后于 {max_last.date()}），"
            f"已对齐至共同交易日 {common_last.date()} 仅作预览"
        )
        panel = {c: panel[c].loc[:common_last] for c in codes}

    main_df = panel[params.main_code]
    if len(main_df) < params.ma_window:
        raise RuntimeError(f"{params.main_code} 历史日线不足 {params.ma_window} 根，无法计算 MA{params.ma_window}")

    last_date = main_df.index[-1]
    last_date_str = last_date.strftime("%Y-%m-%d")

    # 1. 回放 MA160 滞回带状态机
    sig_arr, ma_arr = replay_ma_signal(
        main_df["close"].values, params.ma_window, params.upper_mult
    )
    hold_main = bool(sig_arr[-1])
    close_adj = float(main_df["close"].iloc[-1])
    raw_prices = {
        c: float(panel[c]["raw_close"].iloc[-1]) if "raw_close" in panel[c].columns else float(panel[c]["close"].iloc[-1])
        for c in codes
    }
    ma_val = float(ma_arr[-1])
    upper_val = ma_val * params.upper_mult
    dev_pct = (close_adj / ma_val - 1.0) * 100.0

    start_idx = len(sig_arr) - 1
    while start_idx > params.ma_window and sig_arr[start_idx - 1] == hold_main:
        start_idx -= 1
    state_start_date = main_df.index[start_idx].strftime("%Y-%m-%d")
    hold_cal_days = (last_date - main_df.index[start_idx]).days

    desired_state_key, target_weights = target_for_state(hold_main, params)

    # 2. 解析历史持久化状态（兼容 v2 缺 plan_id/created_date）
    previous = state if state.get("version") in (2, 3) else {}
    if previous.get("last_date", "") > last_date_str:
        raise ValueError("行情日期早于已保存的实盘状态")

    saved_weights = dict(previous.get("holdings", {}))
    saved_shares = {c: int(v) for c, v in (previous.get("shares") or {}).items() if int(v) > 0}
    saved_cash = previous.get("cash")
    pending_order = normalize_pending(previous.get("pending"), previous.get("last_date", ""))
    applied_state_key = previous.get("applied_state_key")

    preview_only_holdings = holdings_spec is not None
    cur_shares = None
    cur_cash = None
    total_equity = None

    if shares_spec is not None:
        cur_shares = parse_shares(shares_spec)
        mv = sum(sh * raw_prices[c] for c, sh in cur_shares.items())
        if cash is not None:
            if cash < 0:
                raise ValueError("可用现金 --cash 不能为负")
            cur_cash = float(cash)
            total_equity = mv + cur_cash
        elif capital is not None:
            if capital < mv - 1e-4:
                raise ValueError(f"--capital ({capital:.2f}) 小于当前持仓市值 ({mv:.2f})")
            total_equity = float(capital)
            cur_cash = max(0.0, total_equity - mv)
        else:
            # 严禁在 --shares 模式下省略现金并静默按 0 元处理（否则会误判部分成交已买满！）
            raise ValueError("使用 --shares 时请同时提供当前实际可用现金 --cash（元，可为 0），避免漏填现金误判已买满")
        hold_weights = (
            {c: (sh * raw_prices[c]) / total_equity for c, sh in cur_shares.items()}
            if total_equity > 0 else {}
        )
    elif holdings_spec is not None:
        # 仅预览模式
        _, hold_weights = parse_holdings(holdings_spec, saved_weights)
        if capital is not None and capital > 0:
            total_equity = float(capital)
    else:
        hold_weights = dict(saved_weights)
        if saved_shares or (saved_cash is not None):
            cur_shares = dict(saved_shares)
            mv = sum(sh * raw_prices[c] for c, sh in cur_shares.items())
            cur_cash = float(saved_cash or 0.0)
            total_equity = mv + cur_cash
        elif capital is not None and capital > 0:
            total_equity = float(capital)

    # 3. 严格双向核对 --confirm-fill（先核对原计划目标份数，只对未成交缺口按最新资金重算；
    #    若普通持仓更新已自动结案，再次 --confirm-fill 幂等返回已确认而非报错！）
    fill_confirmed = False
    already_confirmed = False
    auto_closed = False
    partial_fill_gaps = {}
    confirm_msg = None
    close_note = None
    closed_shortfalls = {}
    last_completed = previous.get("last_completed_plan")

    def _build_shortfall_note(shortfalls: dict, shares_now: dict, cash_now: float) -> str | None:
        if not shortfalls:
            return None
        parts = [
            f"{c}({ETF_POOL[c]}) 实际持有 {int(shares_now.get(c, 0)):,} 份，较原计划少 {int(sh):,} 份"
            for c, sh in shortfalls.items()
        ]
        return f"按可用资金上限结案：{'；'.join(parts)}；剩余现金 {cash_now:,.2f} 元不足一手。"

    if confirm_fill:
        if shares_spec is None:
            raise ValueError("确认成交请使用 --shares 与 --cash 传入实际持仓与可用现金")
        if pending_order is None:
            # 幂等确认必须严格核对已完成计划记录与本次实际持仓（防清仓或持仓变动后仍误报已确认！）
            has_extra = any(c not in target_weights for c in cur_shares)
            completed_sh = (last_completed or {}).get("completed_shares")
            completed_state_ok = (
                isinstance(last_completed, dict)
                and last_completed.get("state_key") == desired_state_key
                and applied_state_key == desired_state_key
            )
            if completed_state_ok and not has_extra and isinstance(completed_sh, dict) and cur_shares == completed_sh:
                fill_confirmed = True
                already_confirmed = True
                closed_shortfalls = dict(last_completed.get("funding_shortfalls") or {})
                close_note = _build_shortfall_note(closed_shortfalls, cur_shares, cur_cash)
            else:
                raise ValueError(
                    "当前无未完成待执行计划，且账户实际持仓与上次结案记录不一致，"
                    "请先不带 --confirm-fill 生成最新调仓指令"
                )
        else:
            created_dt = pending_order.get("created_date", "")
            if created_dt >= last_date_str:
                raise ValueError(f"确认成交需在计划生成日({created_dt})之后的交易日执行，当前行情日为 {last_date_str}")

            pend_weights = pending_order.get("target_weights") or {}
            pend_planned = pending_order.get("target_shares")
            chk = plan_executable_share_trades(
                cur_shares, cur_cash, pend_weights, raw_prices, params,
                planned_shares=pend_planned,
            )
            for side, c, cur_s, tgt_s, diff_s in chk["exec_actions"]:
                partial_fill_gaps[c] = diff_s

            if not partial_fill_gaps:
                applied_state_key = pending_order["state_key"]
                closed_shortfalls = dict(chk.get("funding_shortfalls") or {})
                close_note = _build_shortfall_note(closed_shortfalls, cur_shares, cur_cash)
                last_completed = {
                    "plan_id": pending_order.get("plan_id"),
                    "completed_date": last_date_str,
                    "state_key": applied_state_key,
                    "completed_shares": dict(cur_shares),
                    "funding_shortfalls": closed_shortfalls,
                }
                pending_order = None
                fill_confirmed = True
            else:
                gap_strs = [
                    f"{c}{'仍需卖出' if d < 0 else '仍需买入'}{abs(d)}份"
                    for c, d in partial_fill_gaps.items()
                ]
                confirm_msg = "检测到调仓未全部到位（已保留原计划继续提示剩余缺口）：" + "，".join(gap_strs)

    if applied_state_key is None:
        cur_active = set(cur_shares) if cur_shares is not None else set(hold_weights)
        applied_state_key = _infer_state_key_from_holdings(cur_active, params.defense_mode)

    # 4. 计算最新报价与真实可用资金下的可执行整手方案：
    #    若存在同一未完成计划且已有原计划 target_shares，先核对原计划份数，只对未成交部分按最新资金截断！
    same_pending_plan = (pending_order is not None and pending_order.get("state_key") == desired_state_key)
    planned_ref = (
        pending_order.get("target_shares")
        if (same_pending_plan and pending_order.get("target_shares") is not None)
        else None
    )

    exec_plan = None
    lot_alloc, rem_cash = None, None
    target_shares = None

    if cur_shares is not None and cur_cash is not None:
        exec_plan = plan_executable_share_trades(
            cur_shares, cur_cash, target_weights, raw_prices, params,
            planned_shares=planned_ref,
        )
        target_shares = exec_plan["target_shares"]
        lot_alloc = exec_plan["lot_alloc"]
        rem_cash = exec_plan["rem_cash"]
        total_equity = exec_plan["total_eq"]
    elif total_equity is not None and total_equity > 0 and target_weights:
        lot_alloc, rem_cash = plan_lot_allocation(
            total_equity, target_weights, raw_prices, params.buy_cost_factor
        )
        target_shares = {c: int(info["shares"]) for c, info in lot_alloc.items()}

    # 5. 判断是否需要调仓
    cur_active = set(cur_shares) if cur_shares is not None else set(hold_weights)
    has_non_target = any(c not in target_weights for c in cur_active)
    empty_when_needed = False
    if target_weights:
        if target_shares is not None:
            empty_when_needed = any(v > 0 for v in target_shares.values()) and not cur_active
        else:
            empty_when_needed = not cur_active

    state_mismatch = (applied_state_key != desired_state_key)
    rebalance = (
        state_mismatch
        or has_non_target
        or empty_when_needed
        or (pending_order is not None)
    )

    # 普通持仓更新若已完全满足目标且无非目标残仓 -> 自动结案并保存 completed_shares 与资金缩量说明
    if rebalance and (not has_non_target) and (exec_plan is not None) and (not exec_plan["exec_actions"]):
        rebalance = False
        auto_closed = True
        applied_state_key = desired_state_key
        closed_shortfalls = dict(exec_plan.get("funding_shortfalls") or {})
        close_note = _build_shortfall_note(closed_shortfalls, cur_shares, cur_cash)
        last_completed = {
            "plan_id": pending_order.get("plan_id") if pending_order else f"{last_date_str}:{desired_state_key}",
            "completed_date": last_date_str,
            "state_key": desired_state_key,
            "completed_shares": dict(cur_shares),
            "funding_shortfalls": closed_shortfalls,
        }
        pending_order = None

    # 6. 维护 pending（同一未完成计划保留原始 plan_id、created_date 与原锁定 target_shares）
    if rebalance:
        if same_pending_plan:
            new_pending = dict(pending_order)
            if new_pending.get("target_shares") is None and target_shares is not None:
                new_pending["target_shares"] = dict(target_shares)
        else:
            new_pending = {
                "plan_id": f"{last_date_str}:{desired_state_key}",
                "created_date": last_date_str,
                "date": last_date_str,
                "state_key": desired_state_key,
                "target_weights": dict(target_weights),
                "target_shares": dict(target_shares) if target_shares is not None else None,
            }
    else:
        new_pending = None

    # 7. 生成文字指令（份数模式直接用 exec_plan["exec_actions"]，永远 <= 可用现金且严格整手！）
    actions = []
    if rebalance:
        if exec_plan is not None:
            for side, c, cur_s, tgt_s, diff_s in exec_plan["exec_actions"]:
                act = ("清仓卖出" if tgt_s == 0 else "减仓卖出") if side == "SELL" else ("买入" if cur_s == 0 else "补买")
                actions.append({
                    "mode": "shares", "side": side, "code": c,
                    "cur_shares": cur_s, "target_shares": tgt_s,
                    "delta_shares": diff_s, "label": act,
                })
        else:
            # 预览权重模式：仅提示切仓方向
            for c in sorted(hold_weights):
                if c not in target_weights:
                    actions.append({"mode": "preview", "side": "SELL", "code": c, "label": "清仓卖出"})
                elif target_weights[c] < hold_weights[c] - 0.05:
                    actions.append({"mode": "preview", "side": "SELL", "code": c, "label": f"减仓至{_fmt_pct(target_weights[c])}"})
            for c in sorted(target_weights):
                if c not in hold_weights:
                    actions.append({"mode": "preview", "side": "BUY", "code": c, "label": f"买入至{_fmt_pct(target_weights[c])}"})
                elif target_weights[c] > hold_weights[c] + 0.05:
                    actions.append({"mode": "preview", "side": "BUY", "code": c, "label": f"加仓至{_fmt_pct(target_weights[c])}"})

    new_state = {
        "version": 3,
        "last_date": last_date_str,
        "defense_mode": params.defense_mode,
        "applied_state_key": applied_state_key,
        "holdings": hold_weights,
        "shares": cur_shares if cur_shares is not None else saved_shares,
        "cash": cur_cash if cur_cash is not None else saved_cash,
        "pending": new_pending,
        "last_completed_plan": last_completed,
    }

    return {
        "last_date": last_date,
        "last_dates": {c: d.strftime("%Y-%m-%d") for c, d in last_dates.items()},
        "date_warning": date_warning,
        "hold_main": hold_main,
        "close_adj": close_adj,
        "raw_prices": raw_prices,
        "ma_val": ma_val,
        "upper_val": upper_val,
        "dev_pct": dev_pct,
        "state_start_date": state_start_date,
        "hold_cal_days": hold_cal_days,
        "applied_state_key": applied_state_key,
        "desired_state_key": desired_state_key,
        "preview_only_holdings": preview_only_holdings,
        "holdings": hold_weights,
        "cur_shares": cur_shares,
        "cur_cash": cur_cash,
        "total_equity": total_equity,
        "target": target_weights,
        "target_shares": target_shares,
        "rebalance": rebalance,
        "actions": actions,
        "funding_shortfalls": closed_shortfalls if closed_shortfalls else (exec_plan["funding_shortfalls"] if exec_plan is not None else {}),
        "lot_alloc": lot_alloc,
        "rem_cash": rem_cash,
        "fill_confirmed": fill_confirmed,
        "already_confirmed": already_confirmed,
        "auto_closed": auto_closed,
        "close_note": close_note,
        "partial_fill_gaps": partial_fill_gaps,
        "confirm_msg": confirm_msg,
        "new_state": new_state,
    }


def main():
    ap = argparse.ArgumentParser(prog="signal_qmt.py")
    ap.add_argument("--shares", default=None,
                    help="正式跟踪：当前实际持股份数，如 512890:160000 或 511260:100,518880:1200（空仓传 \"\"）")
    ap.add_argument("--cash", type=float, default=None,
                    help="配合 --shares 传入当前可用现金（元），用于按最新报价精确核算可执行整手")
    ap.add_argument("--holdings", default=None,
                    help="仅用于快速预览（不落盘、不支持 --confirm-fill），如 512890 或 511260:0.45,518880:0.30")
    ap.add_argument("--confirm-fill", action="store_true",
                    help="双向核对买卖实际成交份数并确认上一条待执行计划完成（须配合 --shares 与 --cash）")
    ap.add_argument("--defense", default="70B_30G",
                    choices=["70B_30G", "BOND10", "CASH"],
                    help="空仓防守模式（默认 70B_30G）")
    ap.add_argument("--ma-window", type=int, default=160)
    ap.add_argument("--upper", type=float, default=1.08)
    ap.add_argument("--capital", type=float, default=None,
                    help="可选：预览模式总资金（元），输出各标的独立 100 份整手参考")
    ap.add_argument("--commission", type=float, default=0.0001)
    ap.add_argument("--slip", type=float, default=0.0005)
    ap.add_argument("--no-save", action="store_true", help="只看不写入 state_qmt.json")
    args = ap.parse_args()

    if args.shares is not None and args.holdings is not None:
        ap.error("--shares 与 --holdings 请二选一（正式跟踪与确认成交请用 --shares + --cash）")
    if args.confirm_fill and args.holdings is not None:
        ap.error("--holdings 仅用于预览，确认成交请使用 --shares 与 --cash 按实际份数双向核对")

    params = Params(
        main_code="512890",
        ma_window=args.ma_window,
        upper_mult=args.upper,
        defense_mode=args.defense,
        commission=args.commission,
        slippage=args.slip,
    )

    print("加载 MiniQMT 日线数据（等比前复权 front_ratio + 不复权现价）...")
    panel = fetch_panel(DEFAULT_CODES)
    state = load_state()
    now = market_now()
    session_issue = signal_session_issue(
        (panel[c].index[-1] for c in DEFAULT_CODES), now, state_date=state.get("last_date")
    )
    if args.confirm_fill and session_issue:
        ap.error(f"无法确认成交：{session_issue}")

    res = evaluate_signal(
        panel=panel, state=state, params=params,
        holdings_spec=args.holdings, shares_spec=args.shares,
        cash=args.cash, capital=args.capital,
        decision_at=now, confirm_fill=args.confirm_fill,
    )

    last_date_str = res["last_date"].strftime("%Y-%m-%d")
    if res["date_warning"]:
        print(f"\n⚠️ {res['date_warning']}")
    if res["confirm_msg"]:
        print(f"\n⚠️ {res['confirm_msg']}")
    elif res["already_confirmed"]:
        print(f"\n✅ 已确认：当前计划已结案（状态 {res['applied_state_key']}），无需重复操作")
        if res.get("close_note"):
            print(f"   说明：{res['close_note']}")
    elif res["fill_confirmed"]:
        print(f"\n✅ 已双向确认成交：账户状态已更新为 {res['applied_state_key']}")
        if res.get("close_note"):
            print(f"   说明：{res['close_note']}")
    elif res.get("auto_closed"):
        print(f"\n✅ 本次持仓已达可执行上限并自动结案（状态 {res['applied_state_key']}）")
        if res.get("close_note"):
            print(f"   说明：{res['close_note']}")

    print(f"\n===== {last_date_str} 收盘状态（红利低波 MA{params.ma_window}/{params.upper_mult:.2f}x | 防守 {params.defense_mode}）=====")
    print(f"  512890 最新不复权价 : {res['raw_prices']['512890']:.4f}（等比前复权 {res['close_adj']:.4f}）")
    print(f"  MA{params.ma_window} 买入线      : {res['ma_val']:.4f}（偏离 {res['dev_pct']:+.2f}%）")
    print(f"  {params.upper_mult:.2f}x 止盈上轨    : {res['upper_val']:.4f}（距止盈还差 {(res['upper_val'] / res['close_adj'] - 1.0) * 100.0:+.2f}%）")
    print(f"  当前策略状态        : {res['desired_state_key']}（自 {res['state_start_date']} 起持续 {res['hold_cal_days']} 自然日）")
    print(f"  账户已落地状态      : {res['applied_state_key']}")
    if res["new_state"].get("pending"):
        pnd = res["new_state"]["pending"]
        print(f"  待执行计划          : {pnd.get('plan_id', '-')} (创建日 {pnd.get('created_date', '-')})")

    if session_issue:
        print(f"\n信号：{session_issue}，本次仅预览。")
    elif args.shares is None and args.holdings is None:
        print("\n信号：未传入当前实盘持仓，本次仅预览目标配置。")
    elif args.holdings is not None:
        print("\n信号：--holdings 为权重预览模式（不写入状态）；正式下单与确认成交请用 --shares + --cash。")
        for a in res["actions"]:
            step = "1-先卖" if a["side"] == "SELL" else "2-后买"
            print(f"  [{step}] {a['code']}({ETF_POOL[a['code']]}) {a['label']}")
    elif not res["rebalance"]:
        print("\n信号：无需调仓（已达整手目标或状态键未变，允许权重自然漂移，余款保留现金）")
    else:
        print("\n===== 可执行整手调仓指令（按最新报价与卖出后可用资金核算，先卖后买）=====")
        rows = []
        for a in res["actions"]:
            step = "1-先卖" if a["side"] == "SELL" else "2-后买"
            rows.append({
                "顺序": step,
                "代码": a["code"],
                "名称": ETF_POOL[a["code"]],
                "当前份数": a["cur_shares"],
                "目标份数": a["target_shares"],
                "净买卖份数": f"{a['delta_shares']:+d}",
                "操作": a["label"],
            })
        print(pd.DataFrame(rows).to_string(index=False))
        if res.get("funding_shortfalls"):
            sf_txt = "，".join(f"{c}({ETF_POOL[c]})缺{sh}份" for c, sh in res["funding_shortfalls"].items())
            print(f"  ⚠️ 资金不足提示：以下原计划缺口因当前现金不足 1 手暂未计入买单 -> {sf_txt}")

    if res["lot_alloc"] is not None and res["total_equity"]:
        print(f"\n--- 独立整手目标参考（按总资产 {res['total_equity']:,.0f} 元，余款留现金）---")
        for code, info in res["lot_alloc"].items():
            dt_tag = res["last_dates"][code]
            cur_s = res["cur_shares"].get(code, 0) if res["cur_shares"] is not None else None
            cur_part = f"当前 {cur_s:6d} 份 -> " if cur_s is not None else ""
            warn = " ⚠️ 不足1手,留现金" if info["shares"] < 100 else ""
            print(
                f"  {code}({ETF_POOL[code]}) | 目标 {_fmt_pct(info['target_w'])} -> "
                f"实配 {_fmt_pct(info['actual_w'])} | 现价 {info['price']:.3f}(@{dt_tag}) | "
                f"{cur_part}目标 {info['shares']:6d} 份 | 约 {info['est_mv']:,.0f} 元{warn}"
            )
        print(f"  预计留存现金（含取整余款与预留费）: {res['rem_cash']:,.0f} 元 ({res['rem_cash'] / res['total_equity']:.1%})")

    if args.no_save:
        print("\n（--no-save 模式，未写入状态文件）")
    elif args.shares is None or session_issue:
        print("\n（本次为预览，实盘状态保持原记录）")
    else:
        save_state(res["new_state"])
        print(f"\n状态已保存: {STATE_FILE}")

    if args.shares is None:
        print('提示：请按账户实际持仓传入 --shares 与 --cash，例如：')
        print('  空仓首次启动: python signal_qmt.py --shares "" --cash 200000')
        print('  已有持仓跟踪: python signal_qmt.py --shares 你的代码:实际份数 --cash 可用现金')


if __name__ == "__main__":
    main()
