import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import data
from backtest import run_backtest
from factors import Params
from fetch_premium import _raw_kline, fetch_premium
from market_data import MARKET_TZ, read_daily_csv, signal_session_issue
from premium_data import premium_blocks, premium_history
from signal_qmt import evaluate_signal, main as qmt_main
from research_eval import ew6_benchmark
from walkforward import run_oos


A, B, C = "512890", "159949", "513100"


def bars(values, dates):
    return pd.DataFrame({column: values for column in ("open", "high", "low", "close")}, index=dates)


class ETFRegressionTests(unittest.TestCase):
    def test_intraday_cache_is_excluded_and_refetched_after_close(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"{A}.csv"
            frame = pd.DataFrame({"date": ["2026-12-21", "2026-12-22"], "close": [10, 11]})
            frame.to_csv(path, index=False)
            intraday = pd.Timestamp("2026-12-22 09:48", tz=MARKET_TZ)
            os.utime(path, (intraday.timestamp(), intraday.timestamp()))
            after_close = intraday.replace(hour=16)
            with patch("market_data.market_now", return_value=after_close):
                self.assertEqual(read_daily_csv(path)["date"].tolist(), ["2026-12-21"])
            with patch.object(data, "DATA_DIR", path.parent), patch.object(
                data, "_fetch_remote", return_value=frame
            ) as fetch:
                with patch.object(data, "market_now", return_value=intraday):
                    self.assertEqual(data.load_kline(A)["date"].tolist(), ["2026-12-21"])
                    fetch.assert_not_called()
                with patch.object(data, "market_now", return_value=after_close):
                    self.assertEqual(data.load_kline(A)["date"].tolist(), list(frame["date"]))
                    fetch.assert_called_once_with(A, data._START, "2026-12-22")

    def test_missing_open_does_not_fill_and_stop_remains_pending(self):
        dates = pd.Index(["2026-01-05", "2026-01-06", "2026-01-07",
                          "2026-01-08", "2026-01-09"])
        scores = pd.DataFrame({A: [2, 2, 2, 2, 2], B: [0, 0, 0, 0, 0]}, index=dates)
        panel = {A: bars([100, 100, 85, 100], dates.delete(3)), B: bars([10] * 5, dates)}
        result = run_backtest(scores, panel, Params(stop_pct=.13, stop_sell_all=False),
                              start=dates[0])
        self.assertEqual(result["nav"].loc["2026-01-07"], result["nav"].loc["2026-01-08"])
        self.assertFalse(result["trades"]["date"].eq("2026-01-08").any())
        self.assertEqual(result["trades"].iloc[-1][["date", "code", "price"]].tolist(),
                         ["2026-01-09", A, 100])

    def test_premium_uses_close_and_enforces_release_time_and_expiration(self):
        quote = '{"data":{"sh513100":{"day":[["2026-01-05","100","105", "110", "99", "1"]]}}}'
        with patch("fetch_premium._get", return_value=quote), patch(
            "fetch_premium.market_now", return_value=pd.Timestamp("2026-01-05 16:00", tz=MARKET_TZ)
        ):
            self.assertEqual(float(_raw_kline("sh513100")["close_raw"].iat[0]), 105)

        dates = pd.bdate_range("2026-01-05", periods=6)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"{C}_premium.csv"
            pd.DataFrame({"date": ["2026-01-05"], "premium": [.01]}).to_csv(path, index=False)
            legacy, _ = premium_history([C], dates, path.parent)
            self.assertTrue(legacy[C].isna().all())
            pd.DataFrame({"date": ["2026-01-05"], "premium": [.01],
                          "available_at": ["2026-01-06T18:00:00+08:00"]}).to_csv(path, index=False)
            history, last = premium_history([C], dates, path.parent)
            self.assertEqual(history[C].dropna().index.tolist(), dates[2:4].tolist())
            self.assertEqual(premium_blocks(history.iloc[0], .03), {C})
            self.assertEqual(premium_blocks(history.iloc[2], .03), set())
            self.assertEqual(premium_blocks(history.iloc[-1], .03), {C})
            self.assertEqual(last[C][2], 5)
            live, _ = premium_history([C], dates[:2], path.parent,
                                      pd.Timestamp("2026-01-06 19:00", tz=MARKET_TZ))
            self.assertEqual(live[C].iat[-1], .01)

    def test_premium_replay_estimates_first_observation_after_two_sessions(self):
        dates = pd.to_datetime(["2026-09-29", "2026-09-30", "2026-10-08", "2026-10-09",
                                "2026-10-12", "2026-10-13"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"{C}_premium.csv"
            pd.DataFrame({
                "date": ["2026-09-30", "2026-09-30", "2026-10-08", "2026-10-09"],
                "premium": [.01, .04, .02, .025],
                "available_at": ["2026-10-13T10:00:00+08:00", "2026-10-13T12:00:00+08:00",
                                 "2026-10-13T18:00:00+08:00", "2026-10-13T16:00:00+08:00"],
                "availability_source": ["backfill", "observed", "published", "observed"],
            }).to_csv(path, index=False)
            estimated, _ = premium_history([C], dates, path.parent, estimate_history=True)
            self.assertEqual(estimated[C].dropna().to_dict(), {dates[3]: .01, dates[4]: .01})
            live, _ = premium_history([C], dates, path.parent,
                                      pd.Timestamp("2026-10-13 19:00", tz=MARKET_TZ))
            self.assertEqual(live[C].dropna().to_dict(), {dates[-1]: .025})

    def test_premium_refresh_marks_new_values_as_observed(self):
        px = pd.DataFrame({"date": ["2026-01-05", "2026-01-06"], "close_raw": [100, 105]})
        nav = pd.DataFrame({"date": px["date"], "nav": [100, 100]})
        first_seen = pd.Timestamp("2026-01-12 16:00", tz=MARKET_TZ)
        with tempfile.TemporaryDirectory() as folder, patch(
            "fetch_premium.DATA_DIR", Path(folder)
        ), patch("fetch_premium._raw_kline", return_value=px), patch(
            "fetch_premium._unit_nav", return_value=nav
        ), patch("fetch_premium.market_now", side_effect=[first_seen, first_seen + pd.Timedelta(days=1)]), patch(
            "builtins.print"
        ):
            first = fetch_premium(C)
            self.assertTrue(first["availability_source"].eq("backfill").all())
            nav.loc[1, "nav"] = 104
            next_refresh = fetch_premium(C)
        self.assertEqual(len(next_refresh), 3)
        self.assertEqual(next_refresh["availability_source"].tolist(), ["backfill", "backfill", "observed"])

    def test_qmt_uses_unscaled_portfolio_vol_without_feedback_and_live_premium(self):
        dates = pd.bdate_range("2026-10-01", periods=50)
        # Alternating +-2.4% daily moves => annualized vol ~38%, must stay at 0.75 (25%/38% -> 0.66 -> 0.75)
        rets = np.where(np.arange(len(dates)) % 2 == 0, 1.024, 1 / 1.024)
        px = 100.0 * np.cumprod(rets)
        panel = {A: bars(px, dates), C: bars(px, dates)}
        scores = pd.DataFrame({A: 0, C: 1}, index=dates)
        checking_at = dates[-1].tz_localize(MARKET_TZ) + pd.Timedelta(hours=16)
        with tempfile.TemporaryDirectory() as folder:
            pd.DataFrame({"date": dates, "premium": .01,
                          "available_at": checking_at.isoformat(),
                          "availability_source": "backfill"}).to_csv(
                Path(folder) / f"{C}_premium.csv", index=False
            )
            with patch("signal_qmt.score_matrix", return_value=scores):
                result = evaluate_signal(panel, list(panel), {}, top_k=1, holdings_spec="",
                                         vol_target=0.25, vol_target_n=40,
                                         premium_manual={C: .05}, data_dir=Path(folder),
                                         decision_at=checking_at)
            # Live manual premium blocks C, selects A; unscaled vol ~38% -> exposure 0.75
            self.assertEqual(result["no_buy"], {C})
            self.assertEqual(result["exposure"], 0.75)
            self.assertGreater(result["realized_vol"], 0.35)
            self.assertEqual(result["target"], {A: 0.75})
            # Even after 40 sessions of staying reduced, backtest does NOT bounce back to 1.0
            bt = run_backtest(scores, panel, Params(top_k=1, vol_target=0.25, vol_target_n=40),
                              start=dates[0].strftime("%Y-%m-%d"))
            self.assertAlmostEqual(bt["cash"].iloc[-1], 0.25, places=2)

    def test_signal_session_supports_weekend_premarket_and_holidays(self):
        friday = "2026-12-18"
        aligned = [friday, friday]
        sessions = set(pd.bdate_range("2026-12-01", "2026-12-31"))
        sessions.remove(pd.Timestamp("2026-12-21"))  # Simulated exchange holiday
        with patch("market_data._exchange_month", return_value=sessions):
            for date in ("2026-12-19 10:00", "2026-12-21 00:05", "2026-12-21 16:00",
                         "2026-12-22 09:00"):
                self.assertIsNone(signal_session_issue(aligned, pd.Timestamp(date, tz=MARKET_TZ)))
            self.assertIn("已开始", signal_session_issue(aligned, pd.Timestamp("2026-12-22 10:00", tz=MARKET_TZ)))
            self.assertIn("最新应收盘", signal_session_issue(aligned, pd.Timestamp("2026-12-22 16:00", tz=MARKET_TZ)))
            self.assertIn("未对齐", signal_session_issue([friday, "2026-12-17"],
                                                      pd.Timestamp("2026-12-19 10:00", tz=MARKET_TZ)))
            self.assertIn("早于已保存状态", signal_session_issue(
                aligned, pd.Timestamp("2026-12-19 10:00", tz=MARKET_TZ), state_date="2026-12-21"
            ))

    def test_qmt_can_confirm_a_completed_friday_fill_on_saturday(self):
        dates = pd.bdate_range(end="2026-12-18", periods=27)
        panel = {A: bars([100] * len(dates), dates), B: bars([105] * len(dates), dates)}
        scores = pd.DataFrame({A: 0, B: 1}, index=dates)
        state = {"version": 2, "weights": {A: 1}, "last_date": "2026-12-17",
                 "applied_exposure": 1.0,
                 "pending": {"date": "2026-12-17", "target": {B: 1.0}, "exposure": 1.0}}
        now = pd.Timestamp("2026-12-19 10:00", tz=MARKET_TZ)
        argv = ["signal_qmt.py", "--codes", f"{A},{B}", "--top-k", "1",
                "--vol-target", "0", "--premium-limit", "0",
                "--holdings", B, "--confirm-fill", "--entry-px", f"{B}:104"]
        with patch("sys.argv", argv), patch("signal_qmt.fetch_panel", return_value=panel), patch(
            "signal_qmt.market_now", return_value=now
        ), patch("signal_qmt.load_state", return_value=state), patch(
            "signal_qmt.score_matrix", return_value=scores
        ), patch("market_data._exchange_month", return_value=set(dates)), patch(
            "builtins.print"
        ), patch("signal_qmt.save_state") as save_state:
            qmt_main()
        save_state.assert_called_once()
        saved = save_state.call_args.args[0]
        self.assertEqual(saved["weights"], {B: 1.0})
        self.assertEqual(saved["entry_px"], {B: 104})
        self.assertIsNone(saved["pending"])

    def test_qmt_preserves_filled_state_until_next_day_confirmation(self):
        dates = pd.bdate_range("2026-01-05", periods=28)
        panel = {A: bars([102] * len(dates), dates), B: bars([103] * len(dates), dates)}
        scores = pd.DataFrame({A: -1, B: 1}, index=dates)
        options = dict(top_k=1, vol_target=0, premium_limit=0)
        with patch("signal_qmt.score_matrix", return_value=scores), tempfile.TemporaryDirectory() as folder:
            options["data_dir"] = Path(folder)
            first = evaluate_signal(panel, list(panel), {}, holdings_spec=A,
                                    entry_px_override={A: 100}, peak_px_override={A: 113},
                                    **options)
            self.assertEqual(first["target"], {B: 1.0})
            saved = first["new_state"]
            self.assertEqual(saved["weights"], {A: 1})
            self.assertEqual(saved["entry_px"], {A: 100})
            self.assertEqual(saved["peaks"], {A: 113})
            again = evaluate_signal(panel, list(panel), saved, holdings_spec=A, **options)
            self.assertEqual(again["new_state"], saved)
            with self.assertRaisesRegex(ValueError, "确认成交"):
                evaluate_signal(panel, list(panel), saved, holdings_spec=B, confirm_fill=True, **options)
            next_day = dates[-1] + pd.offsets.BDay()
            for code in panel:
                panel[code].loc[next_day] = panel[code].iloc[-1]
            scores.loc[next_day] = scores.iloc[-1]
            filled = evaluate_signal(panel, list(panel), saved, holdings_spec=B,
                                     confirm_fill=True, entry_px_override={B: 104}, **options)
            self.assertEqual(filled["new_state"]["entry_px"], {B: 104})
            self.assertIsNone(filled["new_state"]["pending"])
            self.assertFalse(filled["rebalance"])

    def test_qmt_uses_confirmed_exposure_tier_during_drift(self):
        dates = pd.bdate_range("2026-01-05", periods=27)
        panel = {A: bars([102] * len(dates), dates), B: bars([103] * len(dates), dates)}
        state = {"version": 2, "weights": {A: .375, B: .375},
                 "last_date": dates[-2].strftime("%Y-%m-%d"), "applied_exposure": .75}
        scores = pd.DataFrame({A: 1, B: -1}, index=dates)
        with patch("signal_qmt.score_matrix", return_value=scores), patch(
            "signal_qmt.portfolio_vol_exposure", return_value=(.75, .33)
        ):
            result = evaluate_signal(panel, list(panel), state, holdings_spec=f"{A}:.42,{B}:.39",
                                     premium_limit=0)
        self.assertFalse(result["rebalance"])
        self.assertEqual(result["new_state"]["weights"], {A: .42, B: .39})

    def test_walkforward_carries_last_signal_into_first_open_of_next_year(self):
        dates = pd.Index(["2019-12-30", "2019-12-31", "2020-01-02", "2020-01-03"])
        panel = {code: bars(np.full(len(dates), 100), dates) for code in (A, B, C)}
        weights = (.3, .3, .4)
        prev = pd.DataFrame({A: [1, -1, 1, 1], B: [0, 0, 0, 0], C: [-1, 1, -1, -1]}, index=dates)
        nxt = pd.DataFrame({A: 1, B: 0, C: -1}, index=dates)
        score_sets = {(20, weights): prev, (25, weights): nxt}
        choices = {2019: ((0, 0), (20, weights, .10)), 2020: ((0, 0), (25, weights, .14))}
        result = run_oos(score_sets, panel, choices)
        buys = result["trades"].loc[result["trades"]["action"] == "买入", ["date", "code"]]
        self.assertEqual(list(buys.itertuples(index=False, name=None)),
                         [("2019-12-31", B), ("2019-12-31", A), ("2020-01-02", C),
                          ("2020-01-03", A)])
        self.assertLess(result["nav"].loc["2020-01-02"], result["nav"].loc["2019-12-31"])

    def test_walkforward_new_stop_uses_existing_holding_peak(self):
        dates = pd.Index(["2019-12-27", "2019-12-30", "2019-12-31", "2020-01-02", "2020-01-03"])
        panel = {A: bars([100, 100, 115, 107, 107], dates),
                 B: bars([100] * 5, dates), C: bars([100] * 5, dates)}
        weights = (.3, .3, .4)
        scores = pd.DataFrame({A: 1, B: 0, C: -1}, index=dates)
        score_sets = {(25, weights): scores}
        choices = {2019: ((0, 0), (25, weights, .13)), 2020: ((0, 0), (25, weights, .05))}
        result = run_oos(score_sets, panel, choices)
        exits = result["trades"].query("action == '卖出'")
        self.assertEqual(exits[["date", "code"]].values.tolist(), [["2020-01-03", A]])

    def test_ew6_benchmark_captures_cumulative_return_after_missing_bar(self):
        dates = pd.Index(["2026-01-05", "2026-01-06", "2026-01-07"])
        panel = {
            A: bars([100.0, 120.0], dates.delete(1)),
            B: bars([100.0, 100.0, 100.0], dates),
        }
        nav = ew6_benchmark(panel, dates[0])
        self.assertAlmostEqual(nav.iloc[1], 1.0, places=12)
        self.assertAlmostEqual(nav.iloc[-1], 1.10, places=12)


if __name__ == "__main__":
    unittest.main()
