"""用截至上一年底的数据选参，在连续账户里执行逐年样本外策略。"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import run_backtest
from factors import composite_scores, factor_matrices
from market_data import read_daily_csv
from run import _params_from, _parse_args


BASE = Path(__file__).parent
TRAIN_START = "2014-01-01"
OOS_START = 2019
WINDOWS = (20, 25, 30)
WEIGHTS = ((0.3, 0.3, 0.4), (1 / 3, 1 / 3, 1 / 3), (0.4, 0.3, 0.3))
STOPS = (0.10, 0.12, 0.14)
DEFAULT_ARGS = _parse_args(["backtest"])
DEFAULT = (DEFAULT_ARGS.window, tuple(map(float, DEFAULT_ARGS.weights.split(","))), DEFAULT_ARGS.stop)


def make_params(window, weights, stop):
    return _params_from(_parse_args([
        "backtest", "--window", str(window), "--weights", ",".join(map(str, weights)),
        "--stop", str(stop),
    ]))


def choose_parameters(score_sets, panel, years):
    """Rank each candidate using only the NAV prefix ending before that fold."""
    best = {}
    last_train_date = f"{max(years) - 1}-12-31"
    for (window, weights), scores in score_sets.items():
        training_scores = scores.loc[:last_train_date]
        for stop in STOPS:
            config = (window, weights, stop)
            nav = run_backtest(training_scores, panel, make_params(*config),
                               start=TRAIN_START)["nav"]
            for year in years:
                prefix = nav.loc[:f"{year - 1}-12-31"]
                if len(prefix) < 2:
                    continue
                ann = (prefix.iloc[-1] / prefix.iloc[0]) ** (252 / len(prefix)) - 1
                drawdown = (prefix / prefix.cummax() - 1).min()
                calmar = ann / -drawdown if drawdown < 0 else (np.inf if ann > 0 else 0.0)
                rank = (calmar, ann)
                if year not in best or rank > best[year][0]:
                    best[year] = (rank, config)
    if set(best) != set(years):
        missing = sorted(set(years) - set(best))
        raise ValueError(f"样本外年份缺少样本内数据：{missing}")
    return best


def run_oos(score_sets, panel, choices):
    """Switch only the close's signal and stop rule, keeping the account continuous.

    The first fold starts from cash. The first open of every later fold still
    executes the preceding session's signal. Its first close uses the new rule.
    """
    frames = []
    stop_dates = []
    for year, (_, (window, weights, stop)) in sorted(choices.items()):
        frame = score_sets[window, weights].loc[f"{year}-01-01":f"{year}-12-31"]
        frames.append(frame)
        stop_dates.append(pd.Series(stop, index=frame.index))
    scores = pd.concat(frames)
    return run_backtest(scores, panel, make_params(*DEFAULT),
                        start=f"{min(choices)}-01-01", stop_by_date=pd.concat(stop_dates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data_qmt",
                        help="六只默认 ETF 的日线 CSV 目录")
    args = parser.parse_args()
    codes = DEFAULT_ARGS.codes.split(",")
    panel = {code: read_daily_csv(args.data_dir / f"{code}.csv").set_index("date")
             for code in codes}
    dates = pd.Index(sorted({date for frame in panel.values() for date in frame.index}))
    years = sorted({int(date[:4]) for date in dates if int(date[:4]) >= OOS_START})
    if not years:
        raise ValueError("没有样本外交易日")
    score_sets = {}
    for window in sorted(set(WINDOWS) | {DEFAULT[0]}):
        factors = factor_matrices(panel, dates, make_params(window, DEFAULT[1], DEFAULT[2]))
        weights_for_window = WEIGHTS if window in WINDOWS else ()
        for weights in dict.fromkeys((*weights_for_window, DEFAULT[1])):
            score_sets[window, weights] = composite_scores(factors, weights)
        print(f"窗口 {window} 因子矩阵完成", flush=True)

    training_scores = {key: score_sets[key] for key in product(WINDOWS, WEIGHTS)}
    choices = choose_parameters(training_scores, panel, years)
    rolling = run_oos(score_sets, panel, choices)
    default = run_oos(score_sets, panel, {year: ((0, 0), DEFAULT) for year in years})
    daily_returns = rolling["nav"].pct_change()
    for year, ((calmar, _), (window, weights, stop)) in sorted(choices.items()):
        realized = (1 + daily_returns.loc[str(year)].dropna()).prod() - 1
        print(f"{year} 窗口 {window} 权重 {weights} 止损 {stop:.0%} "
              f"样本内卡玛 {calmar:.2f} 样本外收益 {realized:.2%}")
    for label, result in (("逐年选参", rolling), ("固定默认参数", default)):
        metrics = result["metrics"]
        print(f"{label} {metrics['区间']} 年化 {metrics['年化收益']} "
              f"最大回撤 {metrics['最大回撤']} 夏普 {metrics['夏普']}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))
    rolling["nav"].plot(ax=ax, label="Walk-forward")
    default["nav"].plot(ax=ax, label="Default parameters")
    ax.set_title(f"Walk-forward vs default ({years[0]}–{years[-1]})")
    ax.legend()
    ax.grid(alpha=0.3)
    output = BASE / "output" / "walkforward_oos.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"净值对比图 {output}")


if __name__ == "__main__":
    main()
