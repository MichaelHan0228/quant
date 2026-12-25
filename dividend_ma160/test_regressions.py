"""回归单元测试套件（对齐 etf_rotation/test_regressions.py 风格）。

运行：python -m unittest test_regressions.py -v
覆盖：
1. 512890 2021-10-25 1:2 拆分复权精确保留停牌期 -2.26% 变动，未知大幅折算触发抛错守护；
2. 真实份额 + 可用现金 + 公告精确分红发放日（含 511260 2026-03-25 -> 03-30 T+3）；
3. 收益起点对齐初始本金 1.0，标准日收益年化夏普与 70B_30G/BOND10/CASH 基准复算一致；
4. 缺行情/停牌保护：持有日缺黄金沿用最后有效价无假回撤；建仓日缺黄金整篮顺延不跳过；
5. 独立整手分配：3 万元账户国债买 1 手，余款留现金绝不塞给黄金；
6. signal_qmt 状态机：
   - 盘中/行情未对齐仅预览不改状态、标出日期不一致警告；
   - 3 万元账户建仓 70B_30G 后次日黄金暴跌 15%，rebalance=False 零误补单；
   - 正反模式切换（70B_30G <-> BOND10 <-> CASH）生成先卖后买精确指令（含 BOND10->70B_30G 先减国债再买黄金）；
   - pending 与 --confirm-fill 确认成交完整生命周期。
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as bt
import data as dt_mod
import market_data as md
import signal_qmt as sq
from strategy import Params, plan_lot_allocation, replay_ma_signal


def _make_qmt_panel_from_local(panel: dict) -> dict:
    """将 data.py 加载的本地 panel 转为 signal_qmt.py 所需的 DatetimeIndex + close(前复权)/raw_close 格式。"""
    out = {}
    for code, df in panel.items():
        d = pd.DataFrame({
            "open": df["adj_open"].values,
            "close": df["adj_close"].values,
            "high": df["adj_close"].values,
            "low": df["adj_close"].values,
            "volume": df["volume"].values,
            "raw_close": df["close"].values,
        }, index=pd.to_datetime(df.index))
        out[code] = d
    return out


class TestDividendMA160Regressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = dt_mod.load_panel(dt_mod.DEFAULT_CODES, refresh=False)
        cls.qmt_panel = _make_qmt_panel_from_local(cls.panel)

    def test_01_split_adjustment_and_unknown_guard(self):
        df512 = self.panel["512890"]
        r = df512.loc["2021-10-25", "adj_close"] / df512.loc["2021-10-21", "adj_close"] - 1.0
        self.assertAlmostEqual(r, -0.022575, places=3)

        # 验证信号翻转点：2021-11-02 收盘买入、2022-02-10 收盘切防守
        sig, _ = replay_ma_signal(df512["adj_close"].values, 160, 1.08)
        s = pd.Series(sig, index=df512.index)
        self.assertFalse(bool(s.loc["2021-11-01"]))
        self.assertTrue(bool(s.loc["2021-11-02"]))
        self.assertTrue(bool(s.loc["2022-02-09"]))
        self.assertFalse(bool(s.loc["2022-02-10"]))

        # 未登记大幅折算（>20%）必须抛错
        fake = pd.DataFrame({
            "date": ["2025-01-02", "2025-01-03"],
            "open": [2.0, 1.0],
            "close": [2.0, 1.0],
            "preclose": [2.0, 1.0],
            "volume": [1000, 1000],
        })
        with self.assertRaises(ValueError):
            dt_mod.build_corporate_actions_and_adj("599999", fake)

    def test_02_independent_lot_allocation_30k(self):
        # 3 万元账户按 70/30 独立取整：国债只能买 1 手，余款留现金不转给黄金
        raw_px = {"511260": 134.76, "518880": 7.471}
        p = Params(defense_mode="70B_30G")
        alloc, rem_cash = plan_lot_allocation(30_000.0, p.defense_weights, raw_px, p.buy_cost_factor)
        self.assertEqual(alloc["511260"]["shares"], 100)
        self.assertLessEqual(alloc["518880"]["actual_w"], 0.301)
        self.assertGreater(rem_cash, 7_000.0)

    def test_03_backtest_metrics_and_day1_base(self):
        # 校验首日本金 1.0 起点与精确回测结果
        res = bt.run_backtest(self.panel, Params(defense_mode="70B_30G"), init_cash=1_000_000.0)
        raw = res["metrics"]["_raw"]
        # 总收益必须精确等于末期净值 - 1（不因首日收盘归一化抹去首日成本）
        self.assertAlmostEqual(raw["tot"], float(res["nav"].iloc[-1] - 1.0), places=8)
        self.assertGreater(raw["tot"], 4.0)
        self.assertGreater(raw["sharpe"], 1.7)
        self.assertGreater(raw["mdd"], -0.15)
        self.assertEqual(len(res["missing_warnings"]), 0)

    def test_04_missing_bars_valuation_and_deferred_rebalance(self):
        # 4A: 持有期删一天黄金行情 -> 沿用最后有效价估值，不出现 30% 假回撤
        p_hold = {c: df.copy() for c, df in self.panel.items()}
        p_hold["518880"] = p_hold["518880"].drop(index=["2025-07-02"])
        res_h = bt.run_backtest(p_hold, Params(defense_mode="70B_30G"))
        self.assertGreater(res_h["metrics"]["_raw"]["mdd"], -0.15)
        self.assertGreaterEqual(len(res_h["missing_warnings"]), 1)

        # 4B: 建仓日 2025-06-26 删掉黄金行情 -> 顺延至 2025-06-27 切入防守
        p_buy = {c: df.copy() for c, df in self.panel.items()}
        p_buy["518880"] = p_buy["518880"].drop(index=["2025-06-26"])
        res_b = bt.run_backtest(p_buy, Params(defense_mode="70B_30G"))
        sw_dates = set(res_b["switches"]["date"].values)
        self.assertNotIn("2025-06-26", sw_dates)
        self.assertIn("2025-06-27", sw_dates)

    def test_05_exact_dividend_t3_settlement(self):
        # 511260 2026-03-25 除息按公告精确于 2026-03-30 发放
        self.assertEqual(dt_mod.KNOWN_DIV_PAY_DATES[("511260", "2026-03-25")], "2026-03-30")

    def test_06_qmt_signal_no_false_rebuy_after_gold_drop(self):
        # 3 万元账户在 2025-06-26 切入 70B_30G 并按真实份数确认成交（100份国债 + 1200份黄金 + 现金），
        # 次日 2025-06-27 模拟黄金暴跌 15%，但主信号仍为 DEF:70B_30G -> 绝不误触发补单！
        p_d1 = {c: df.loc[:"2025-06-26"].copy() for c, df in self.qmt_panel.items()}
        p_d2 = {c: df.loc[:"2025-06-27"].copy() for c, df in self.qmt_panel.items()}
        p_d2["518880"].loc[pd.Timestamp("2025-06-27"), "close"] *= 0.85
        p_d2["518880"].loc[pd.Timestamp("2025-06-27"), "raw_close"] *= 0.85

        params = Params(defense_mode="70B_30G")
        state_prev = {
            "version": 3,
            "last_date": "2025-06-25",
            "defense_mode": "70B_30G",
            "applied_state_key": "MAIN",
            "holdings": {"512890": 1.0},
            "shares": {"512890": 25000},
            "cash": 0.0,
            "pending": {
                "plan_id": "2025-06-25:DEF:70B_30G",
                "created_date": "2025-06-25",
                "date": "2025-06-25",
                "state_key": "DEF:70B_30G",
                "target_weights": {"511260": 0.70, "518880": 0.30},
                "target_shares": {"511260": 100, "518880": 1200},
            },
        }
        r1 = sq.evaluate_signal(
            p_d1, state_prev, params,
            shares_spec="511260:100,518880:1200", cash=7544.0, confirm_fill=True,
        )
        self.assertTrue(r1["fill_confirmed"])
        self.assertFalse(r1["rebalance"])
        self.assertEqual(r1["applied_state_key"], "DEF:70B_30G")

        # 次日黄金暴跌 15%，状态键未变 -> 绝不误补单！
        r2 = sq.evaluate_signal(
            p_d2, r1["new_state"], params,
            shares_spec="511260:100,518880:1200", cash=7544.0,
        )
        self.assertFalse(r2["rebalance"])
        self.assertEqual(r2["actions"], [])

    def test_07_qmt_signal_bidirectional_mode_switch(self):
        # 在空仓红利期测试 BOND10 -> 70B_30G（先减国债再买黄金）与 70B_30G -> CASH（全清）
        p_day = {c: df.loc[:"2025-06-27"].copy() for c, df in self.qmt_panel.items()}
        state_bond = {
            "version": 3,
            "last_date": "2025-06-26",
            "defense_mode": "BOND10",
            "applied_state_key": "DEF:BOND10",
            "holdings": {"511260": 1.0},
            "shares": {"511260": 1400},
            "cash": 5000.0,
            "pending": None,
        }
        # 反向切换：BOND10 -> 70B_30G（按份数精确先减国债、再买黄金）
        r_rev = sq.evaluate_signal(
            p_day, state_bond, Params(defense_mode="70B_30G"),
            shares_spec="511260:1400", cash=5000.0,
        )
        self.assertTrue(r_rev["rebalance"])
        self.assertEqual(r_rev["actions"][0]["side"], "SELL")
        self.assertEqual(r_rev["actions"][0]["code"], "511260")
        self.assertLess(r_rev["actions"][0]["delta_shares"], 0)
        self.assertEqual(r_rev["actions"][1]["side"], "BUY")
        self.assertEqual(r_rev["actions"][1]["code"], "518880")
        self.assertGreater(r_rev["actions"][1]["delta_shares"], 0)

        # 切换 CASH：70B_30G -> CASH（清仓国债与黄金，无买单）
        state_bg = {
            "version": 3,
            "last_date": "2025-06-26",
            "defense_mode": "70B_30G",
            "applied_state_key": "DEF:70B_30G",
            "holdings": {"511260": 0.70, "518880": 0.30},
            "shares": {"511260": 1000, "518880": 8000},
            "cash": 3000.0,
            "pending": None,
        }
        r_cash = sq.evaluate_signal(
            p_day, state_bg, Params(defense_mode="CASH"),
            shares_spec="511260:1000,518880:8000", cash=3000.0,
        )
        self.assertTrue(r_cash["rebalance"])
        self.assertEqual([a["side"] for a in r_cash["actions"]], ["SELL", "SELL"])

    def test_08_qmt_signal_date_mismatch_and_session_guard(self):
        p_stale = {c: df.copy() for c, df in self.qmt_panel.items()}
        p_stale["518880"] = p_stale["518880"].iloc[:-2]
        r = sq.evaluate_signal(p_stale, {}, Params(), holdings_spec="512890")
        self.assertIsNotNone(r["date_warning"])
        self.assertIn("518880", r["date_warning"])

        issue = md.signal_session_issue(
            (p_stale[c].index[-1] for c in dt_mod.DEFAULT_CODES),
            pd.Timestamp("2026-12-24 16:00", tz=md.MARKET_TZ),
        )
        self.assertEqual(issue, "各标的最新收盘日期未对齐")

        # 固定选周五交易日盘中（2026-12-25 10:30），上一收盘日为 2026-12-24，必须拦截为仅预览
        prev_session = pd.Timestamp("2026-12-24")
        intraday_now = pd.Timestamp("2026-12-25 10:30", tz=md.MARKET_TZ)
        issue_intra = md.signal_session_issue([prev_session, prev_session, prev_session], intraday_now)
        self.assertIsNotNone(issue_intra)

    def test_09_state_atomic_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            sp = str(Path(td) / "state_qmt.json")
            st = {"version": 3, "last_date": "2026-12-24", "applied_state_key": "MAIN", "holdings": {"512890": 1.0}, "pending": None}
            sq.save_state(st, sp)
            self.assertEqual(sq.load_state(sp), st)

    def test_10_partial_fill_rejected_and_zero_lot_allowed(self):
        # 10A: 份数模式只成交 1000 份 -> 拒绝完成，保留原计划日期并提示剩余整手缺口
        p_day = {c: df.loc[:"2025-09-23"].copy() for c, df in self.qmt_panel.items()}
        px_main = float(p_day["512890"]["raw_close"].iloc[-1])
        st_main = {
            "version": 3, "last_date": "2025-09-22", "defense_mode": "70B_30G",
            "applied_state_key": "DEF:70B_30G", "holdings": {}, "shares": {}, "cash": 100_000.0,
            "pending": {
                "plan_id": "2025-09-22:MAIN", "created_date": "2025-09-22",
                "state_key": "MAIN", "target_weights": {"512890": 1.0},
                "target_shares": {"512890": 86000},
            },
        }
        r_s = sq.evaluate_signal(p_day, st_main, Params(), shares_spec="512890:1000", cash=98850.0, confirm_fill=True)
        self.assertFalse(r_s["fill_confirmed"])
        self.assertTrue(r_s["rebalance"])
        self.assertGreater(r_s["partial_fill_gaps"]["512890"], 80000)
        self.assertEqual(r_s["actions"][0]["delta_shares"] % 100, 0)
        self.assertLessEqual(r_s["actions"][0]["delta_shares"] * px_main * Params().buy_cost_factor, 98850.0 + 1e-6)
        self.assertEqual(r_s["new_state"]["pending"]["created_date"], "2025-09-22")

        # 10B: 1 万元小资金预算买不起 1 手国债（目标 511260:0, 518880:400），实持 0 份国债合法确认！
        p_def = {c: df.loc[:"2025-06-26"].copy() for c, df in self.qmt_panel.items()}
        st_small = {
            "version": 3, "last_date": "2025-06-25", "defense_mode": "70B_30G",
            "applied_state_key": "MAIN", "holdings": {}, "shares": {}, "cash": 10_000.0,
            "pending": {
                "plan_id": "2025-06-25:DEF:70B_30G", "created_date": "2025-06-25",
                "state_key": "DEF:70B_30G", "target_weights": {"511260": 0.70, "518880": 0.30},
                "target_shares": {"511260": 0, "518880": 400},
            },
        }
        r_sm = sq.evaluate_signal(p_def, st_small, Params(), shares_spec="518880:400", cash=7000.0, confirm_fill=True)
        self.assertTrue(r_sm["fill_confirmed"])
        self.assertFalse(r_sm["rebalance"])
        self.assertIsNone(r_sm["new_state"]["pending"])

    def test_16_buy_order_respects_live_price_and_cash_and_50_share_lot(self):
        # 10 万元现金昨日按 1.00 锁 99,900 份，次日涨到 1.05 元 -> 指令必须自动核算为 <= 10 万可用资金的整手（95,100 份）！
        p_day = {c: df.loc[:"2025-09-23"].copy() for c, df in self.qmt_panel.items()}
        p_day["512890"].loc[pd.Timestamp("2025-09-23"), "raw_close"] = 1.05
        st_locked = {
            "version": 3, "last_date": "2025-09-22", "defense_mode": "70B_30G",
            "applied_state_key": "DEF:70B_30G", "holdings": {}, "shares": {}, "cash": 100_000.0,
            "pending": {
                "plan_id": "2025-09-22:MAIN", "created_date": "2025-09-22",
                "state_key": "MAIN", "target_weights": {"512890": 1.0},
                "target_shares": {"512890": 99900},
            },
        }
        params = Params()
        r = sq.evaluate_signal(p_day, st_locked, params, shares_spec="", cash=100_000.0)
        cmd_buy = r["actions"][0]["delta_shares"]
        ref_tgt = r["lot_alloc"]["512890"]["shares"]
        self.assertEqual(cmd_buy, ref_tgt)
        self.assertEqual(cmd_buy % 100, 0)
        self.assertLessEqual(cmd_buy * 1.05 * params.buy_cost_factor, 100_000.0)

        # 若已持有 (ref_tgt - 50) 份，且可用现金仅 60 元（真正只差 50 份、不足 1 手 105 元）
        # -> 不再提示买 50 份非整手，且确认成交合法通过！
        have_odd = ref_tgt - 50
        r_odd = sq.evaluate_signal(
            p_day, st_locked, params,
            shares_spec=f"512890:{have_odd}", cash=60.0, confirm_fill=True,
        )
        self.assertTrue(r_odd["fill_confirmed"])
        self.assertEqual(r_odd["actions"], [])

    def test_17_confirm_fill_checks_both_sell_and_buy_sides(self):
        # 纯债(1400份国债)切 70B_30G（目标留 ~1000 份国债 + 买黄金），若黄金买够了但国债仍剩 1400 份未减持 -> 必须拒绝确认完成！
        p_def = {c: df.loc[:"2025-06-27"].copy() for c, df in self.qmt_panel.items()}
        st_rev = {
            "version": 3, "last_date": "2025-06-26", "defense_mode": "70B_30G",
            "applied_state_key": "DEF:BOND10", "holdings": {"511260": 1.0},
            "shares": {"511260": 1400}, "cash": 5000.0,
            "pending": {
                "plan_id": "2025-06-26:DEF:70B_30G", "created_date": "2025-06-26",
                "state_key": "DEF:70B_30G", "target_weights": {"511260": 0.70, "518880": 0.30},
            },
        }
        # 假设用户黄金已经买了 8100 份，但国债 1400 份没卖掉（严重超配！）
        r = sq.evaluate_signal(
            p_def, st_rev, Params(defense_mode="70B_30G"),
            shares_spec="511260:1400,518880:8100", cash=1000.0, confirm_fill=True,
        )
        self.assertFalse(r["fill_confirmed"])
        self.assertIn("511260", r["partial_fill_gaps"])
        self.assertLess(r["partial_fill_gaps"]["511260"], 0)  # 负数表示仍需卖出！

    def test_18_holdings_weight_mode_is_preview_only(self):
        p_day = {c: df.loc[:"2025-09-23"].copy() for c, df in self.qmt_panel.items()}
        with self.assertRaises(ValueError):
            sq.evaluate_signal(p_day, {}, Params(), holdings_spec="512890:0.01", confirm_fill=True)

    def test_19_legacy_v2_state_without_plan_id_compatible(self):
        # 旧版 v2 state_qmt.json 缺 plan_id 与 created_date -> 自动兼容补齐，零 KeyError！
        p_d1 = {c: df.loc[:"2025-06-26"].copy() for c, df in self.qmt_panel.items()}
        legacy_v2 = {
            "version": 2, "last_date": "2025-06-25", "defense_mode": "70B_30G",
            "applied_state_key": "MAIN", "holdings": {"512890": 1.0},
            "pending": {"date": "2025-06-25", "state_key": "DEF:70B_30G", "target": {"511260": 0.7, "518880": 0.3}},
        }
        r = sq.evaluate_signal(p_d1, legacy_v2, Params(defense_mode="70B_30G"), shares_spec="512890:25000", cash=0.0)
        pnd = r["new_state"]["pending"]
        self.assertEqual(pnd["created_date"], "2025-06-25")
        self.assertEqual(pnd["plan_id"], "2025-06-25:DEF:70B_30G")

    def test_20_confirm_fill_after_gold_drop_15pct_no_extra_buy(self):
        # 3 万元账户按原计划买齐 100 份国债 + 1200 份黄金，确认前黄金暴跌 15%
        # -> 核对原计划已买齐，必须直接确认完成，绝不要求再买 100 份黄金！
        p_d1 = {c: df.loc[:"2025-06-26"].copy() for c, df in self.qmt_panel.items()}
        p_d1["518880"].loc[pd.Timestamp("2025-06-26"), "raw_close"] *= 0.85
        p_d1["518880"].loc[pd.Timestamp("2025-06-26"), "close"] *= 0.85

        st_prev = {
            "version": 3, "last_date": "2025-06-25", "defense_mode": "70B_30G",
            "applied_state_key": "MAIN", "holdings": {"512890": 1.0},
            "shares": {"512890": 25000}, "cash": 0.0,
            "pending": {
                "plan_id": "2025-06-25:DEF:70B_30G", "created_date": "2025-06-25",
                "state_key": "DEF:70B_30G", "target_weights": {"511260": 0.70, "518880": 0.30},
                "target_shares": {"511260": 100, "518880": 1200},
            },
        }
        r = sq.evaluate_signal(
            p_d1, st_prev, Params(defense_mode="70B_30G"),
            shares_spec="511260:100,518880:1200", cash=7544.0, confirm_fill=True,
        )
        self.assertTrue(r["fill_confirmed"])
        self.assertFalse(r["rebalance"])
        self.assertEqual(r["actions"], [])
        self.assertIsNone(r["new_state"]["pending"])

    def test_21_missing_cash_with_shares_raises_error(self):
        # 目标 99,900 份、实持仅 100 份，省略 --cash 必须报错，绝不把现金静默当 0 元错误确认完成！
        p_day = {c: df.loc[:"2025-09-23"].copy() for c, df in self.qmt_panel.items()}
        st_main = {
            "version": 3, "last_date": "2025-09-22", "defense_mode": "70B_30G",
            "applied_state_key": "DEF:70B_30G", "holdings": {}, "shares": {}, "cash": 100_000.0,
            "pending": {
                "plan_id": "2025-09-22:MAIN", "created_date": "2025-09-22",
                "state_key": "MAIN", "target_weights": {"512890": 1.0},
                "target_shares": {"512890": 99900},
            },
        }
        with self.assertRaises(ValueError):
            sq.evaluate_signal(p_day, st_main, Params(), shares_spec="512890:100", cash=None, confirm_fill=True)
        with self.assertRaises(ValueError):
            sq.evaluate_signal(p_day, st_main, Params(), shares_spec="512890:100", cash=None, confirm_fill=False)

    def test_22_auto_closed_plan_then_confirm_fill_is_idempotent(self):
        # 普通持仓更新已买齐自动结案后，再次运行 --confirm-fill 应幂等返回已确认，而非报错！
        p_d1 = {c: df.loc[:"2025-06-26"].copy() for c, df in self.qmt_panel.items()}
        st_prev = {
            "version": 3, "last_date": "2025-06-25", "defense_mode": "70B_30G",
            "applied_state_key": "MAIN", "holdings": {"512890": 1.0},
            "shares": {"512890": 25000}, "cash": 0.0,
            "pending": {
                "plan_id": "2025-06-25:DEF:70B_30G", "created_date": "2025-06-25",
                "state_key": "DEF:70B_30G", "target_weights": {"511260": 0.70, "518880": 0.30},
                "target_shares": {"511260": 100, "518880": 1200},
            },
        }
        # Step 1: 普通更新已全部买齐 -> 自动结案
        r1 = sq.evaluate_signal(
            p_d1, st_prev, Params(defense_mode="70B_30G"),
            shares_spec="511260:100,518880:1200", cash=7544.0, confirm_fill=False,
        )
        self.assertFalse(r1["rebalance"])
        self.assertIsNone(r1["new_state"]["pending"])
        self.assertEqual(r1["applied_state_key"], "DEF:70B_30G")

        # Step 2: 随后用户再跑 --confirm-fill -> 幂等返回 fill_confirmed=True & already_confirmed=True，不报错！
        r2 = sq.evaluate_signal(
            p_d1, r1["new_state"], Params(defense_mode="70B_30G"),
            shares_spec="511260:100,518880:1200", cash=7544.0, confirm_fill=True,
        )
        self.assertTrue(r2["fill_confirmed"])
        self.assertTrue(r2["already_confirmed"])
        self.assertFalse(r2["rebalance"])

    def test_23_cleared_position_cannot_duplicate_confirm(self):
        # 已确认的红利仓后来被清空，再跑 --confirm-fill 必须报错，绝不能既报「已确认」又报「买入 99,900 份」！
        p_day = {c: df.loc[:"2025-09-24"].copy() for c, df in self.qmt_panel.items()}
        st_done = {
            "version": 3, "last_date": "2025-09-23", "defense_mode": "70B_30G",
            "applied_state_key": "MAIN", "holdings": {"512890": 1.0},
            "shares": {"512890": 86000}, "cash": 100.0, "pending": None,
            "last_completed_plan": {
                "plan_id": "2025-09-22:MAIN", "completed_date": "2025-09-23",
                "state_key": "MAIN", "completed_shares": {"512890": 86000},
            },
        }
        with self.assertRaises(ValueError):
            sq.evaluate_signal(p_day, st_done, Params(), shares_spec="", cash=100_000.0, confirm_fill=True)

    def test_24_cash_enough_for_one_lot_not_both_rounded_to_zero(self):
        # 债金各差 1 手（国债 ~13,664/手, 黄金 ~739/手，合计 ~14,403），现金有 13,800 元足够买 1 手国债
        # -> 绝不能在等比缩减后两笔全取整成 0 并把计划结案！必须给出买入 100 份国债并保持未完成！
        p_def = {c: df.loc[:"2025-06-26"].copy() for c, df in self.qmt_panel.items()}
        p_def["511260"].loc[pd.Timestamp("2025-06-26"), "raw_close"] = 135.0
        p_def["518880"].loc[pd.Timestamp("2025-06-26"), "raw_close"] = 7.5
        st_prev = {
            "version": 3, "last_date": "2025-06-25", "defense_mode": "70B_30G",
            "applied_state_key": "MAIN", "holdings": {}, "shares": {}, "cash": 30_000.0,
            "pending": {
                "plan_id": "2025-06-25:DEF:70B_30G", "created_date": "2025-06-25",
                "state_key": "DEF:70B_30G", "target_weights": {"511260": 0.70, "518880": 0.30},
                "target_shares": {"511260": 100, "518880": 1200},
            },
        }
        # 当前黄金买了 1100 份（差 100 份），国债 0 份（差 100 份），账上现金 13,800 元足够买 1 手国债(13,509)！
        r = sq.evaluate_signal(
            p_def, st_prev, Params(defense_mode="70B_30G"),
            shares_spec="518880:1100", cash=13_800.0, confirm_fill=True,
        )
        self.assertFalse(r["fill_confirmed"])
        self.assertTrue(r["rebalance"])
        self.assertIsNotNone(r["new_state"]["pending"])
        self.assertEqual(r["actions"][0]["code"], "511260")
        self.assertEqual(r["actions"][0]["delta_shares"], 100)
        self.assertEqual(r["funding_shortfalls"].get("518880"), 100)

    def test_25_shortfall_close_note_shown_on_manual_and_auto_close(self):
        # 接续 test_24：买完 100 份国债后，黄金实持 1,100 份（较计划少 100 份），余款 315.26 元不足一手
        # -> 允许按资金上限结案，且手动确认与自动结案均显式输出 close_note 展示实际持仓、少买份数与余款！
        p_def = {c: df.loc[:"2025-06-26"].copy() for c, df in self.qmt_panel.items()}
        p_def["511260"].loc[pd.Timestamp("2025-06-26"), "raw_close"] = 135.0
        p_def["518880"].loc[pd.Timestamp("2025-06-26"), "raw_close"] = 7.5
        st_prev = {
            "version": 3, "last_date": "2025-06-25", "defense_mode": "70B_30G",
            "applied_state_key": "MAIN", "holdings": {}, "shares": {}, "cash": 30_000.0,
            "pending": {
                "plan_id": "2025-06-25:DEF:70B_30G", "created_date": "2025-06-25",
                "state_key": "DEF:70B_30G", "target_weights": {"511260": 0.70, "518880": 0.30},
                "target_shares": {"511260": 100, "518880": 1200},
            },
        }
        # 25A: 手动确认 --confirm-fill
        r_man = sq.evaluate_signal(
            p_def, st_prev, Params(defense_mode="70B_30G"),
            shares_spec="511260:100,518880:1100", cash=315.26, confirm_fill=True,
        )
        self.assertTrue(r_man["fill_confirmed"])
        self.assertIsNone(r_man["new_state"]["pending"])
        self.assertIsNotNone(r_man["close_note"])
        self.assertIn("1,100", r_man["close_note"])
        self.assertIn("100", r_man["close_note"])
        self.assertIn("315.26", r_man["close_note"])

        # 25B: 普通更新自动结案 -> 同样显式返回 auto_closed=True 和 close_note，且后续重复确认仍保留 close_note
        r_auto = sq.evaluate_signal(
            p_def, st_prev, Params(defense_mode="70B_30G"),
            shares_spec="511260:100,518880:1100", cash=315.26, confirm_fill=False,
        )
        self.assertTrue(r_auto["auto_closed"])
        self.assertIsNone(r_auto["new_state"]["pending"])
        self.assertIn("315.26", r_auto["close_note"])
        r_dup = sq.evaluate_signal(
            p_def, r_auto["new_state"], Params(defense_mode="70B_30G"),
            shares_spec="511260:100,518880:1100", cash=315.26, confirm_fill=True,
        )
        self.assertTrue(r_dup["already_confirmed"])
        self.assertIn("315.26", r_dup["close_note"])

    def test_11_lot_aligned_30k_no_contradictory_add_instruction(self):
        # 3 万元账户已精确持有 100 份国债 + 1200 份黄金（恰好等于整手目标），绝不再提示两只加仓！
        p_def = {c: df.loc[:"2025-06-26"].copy() for c, df in self.qmt_panel.items()}
        r = sq.evaluate_signal(
            p_def, {}, Params(defense_mode="70B_30G"),
            shares_spec="511260:100,518880:1200", cash=7544.0,
        )
        self.assertFalse(r["rebalance"])
        self.assertEqual(r["actions"], [])

    def test_12_update_holdings_then_confirm_fill_keeps_plan_date(self):
        # 次日 6/26 先用 --shares 更新持仓（不加 --confirm-fill），再同日执行 --confirm-fill 不得报日期错！
        p_d1 = {c: df.loc[:"2025-06-26"].copy() for c, df in self.qmt_panel.items()}
        st_prev = {
            "version": 3, "last_date": "2025-06-25", "defense_mode": "70B_30G",
            "applied_state_key": "MAIN", "holdings": {"512890": 1.0},
            "shares": {"512890": 25000}, "cash": 0.0,
            "pending": {
                "plan_id": "2025-06-25:DEF:70B_30G", "created_date": "2025-06-25",
                "state_key": "DEF:70B_30G", "target_weights": {"511260": 0.70, "518880": 0.30},
                "target_shares": {"511260": 100, "518880": 1200},
            },
        }
        # Step 1: 6/26 先更新持仓（只买了一半黄金，没加 --confirm-fill）
        r_upd = sq.evaluate_signal(
            p_d1, st_prev, Params(defense_mode="70B_30G"),
            shares_spec="511260:100,518880:600", cash=12000.0, confirm_fill=False,
        )
        self.assertEqual(r_upd["new_state"]["pending"]["created_date"], "2025-06-25")
        self.assertEqual(r_upd["new_state"]["pending"]["plan_id"], "2025-06-25:DEF:70B_30G")

        # Step 2: 同日 6/26 买齐剩余 600 份黄金后再跑 --confirm-fill -> 顺利确认！
        r_ok = sq.evaluate_signal(
            p_d1, r_upd["new_state"], Params(defense_mode="70B_30G"),
            shares_spec="511260:100,518880:1200", cash=7544.0, confirm_fill=True,
        )
        self.assertTrue(r_ok["fill_confirmed"])
        self.assertFalse(r_ok["rebalance"])
        self.assertIsNone(r_ok["new_state"]["pending"])

    def test_13_data_fallback_filters_intraday_bar(self):
        # 模拟远程拉取失败回退本地旧缓存，缓存若在盘中(10:30)写入含当日未收盘 K 线，必须剔除！
        import os
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            for code in dt_mod.DEFAULT_CODES:
                sub = self.panel[code].iloc[-10:].reset_index()[["date", "open", "close", "preclose", "volume"]].copy()
                # 追加一条当日未收盘伪盘中行
                today_str = md.market_now().strftime("%Y-%m-%d")
                extra = sub.iloc[-1:].copy()
                extra["date"] = today_str
                pd.concat([sub, extra], ignore_index=True).to_csv(tdir / f"{code}.csv", index=False)
                # 把文件 mtime 设成当日 10:30（盘中！）
                mid_ts = pd.Timestamp(f"{today_str} 10:30:00", tz=md.MARKET_TZ).timestamp()
                os.utime(tdir / f"{code}.csv", (mid_ts, mid_ts))

            orig_fetch = dt_mod._fetch_remote_batch
            def _boom(*a, **kw):
                raise RuntimeError("模拟远程维护失败")
            dt_mod._fetch_remote_batch = _boom
            try:
                p_fb = dt_mod.load_panel(dt_mod.DEFAULT_CODES, refresh=True, data_dir=tdir)
            finally:
                dt_mod._fetch_remote_batch = orig_fetch
            today_str = md.market_now().strftime("%Y-%m-%d")
            for code in dt_mod.DEFAULT_CODES:
                self.assertNotIn(today_str, p_fb[code].index, f"{code} 备用缓存漏入了盘中未收盘 K 线")

    def test_14_backtest_union_calendar_when_512890_suspended(self):
        # 模拟 512890 在防守持有期 2025-07-02 停牌（缺行），但债券和黄金正常交易 -> 回测绝不跳过 2025-07-02！
        p_susp = {c: df.copy() for c, df in self.panel.items()}
        p_susp["512890"] = p_susp["512890"].drop(index=["2025-07-02"])
        res = bt.run_backtest(p_susp, Params(defense_mode="70B_30G"))
        self.assertIn(pd.Timestamp("2025-07-02"), res["nav"].index)

    def test_15_qmt_fetch_uses_front_ratio(self):
        for fname in ("signal_qmt.py", "fetch_qmt_data.py"):
            txt = (Path(__file__).parent / fname).read_text(encoding="utf-8")
            self.assertIn('dividend_type="front_ratio"', txt)
            self.assertNotIn('dividend_type="front"', txt)


if __name__ == "__main__":
    unittest.main()
