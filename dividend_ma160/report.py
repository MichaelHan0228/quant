"""报告输出：终端摘要 + CSV + 净值/回撤对比图（风格对齐 etf_rotation）。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import ETF_POOL

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).parent / "output"


def print_metrics(metrics: dict):
    print("\n===== 回测绩效 =====")
    for k, v in metrics.items():
        if k.startswith("_"):
            continue
        if k == "逐年收益":
            print("  逐年收益:")
            for y, r in v.items():
                print(f"    {y}: {r}")
        else:
            print(f"  {k}: {v}")


def print_trades(trades: pd.DataFrame, last_n: int = 12):
    if trades.empty:
        return
    t = trades.copy()
    t["名称"] = t["code"].map(lambda c: ETF_POOL.get(c, ("", c))[1])
    print(f"\n===== 最近 {last_n} 笔成交 =====")
    print(t.tail(last_n).to_string(index=False))


def save_report(result: dict, tag: str = "backtest"):
    OUT_DIR.mkdir(exist_ok=True)
    nav, bench, trades = result["nav"], result["bench"], result["trades"]
    nav_df = pd.DataFrame({"nav": nav, "bench_512890": bench})
    nav_df.to_csv(OUT_DIR / f"{tag}_nav.csv")
    trades.to_csv(OUT_DIR / f"{tag}_trades.csv", index=False)
    result["switches"].to_csv(OUT_DIR / f"{tag}_switches.csv", index=False)

    mode = result["params"].defense_mode
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(nav.index, nav.values, lw=1.4, label=f"红利MA160 + 防守({mode})")
    ax1.plot(bench.index, bench.values, lw=1.1, ls="--", alpha=0.8, label="买入持有 512890")
    ax1.set_yscale("log")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.set_title(f"红利低波 MA160 择时防守策略 ({mode})")

    dd = nav / nav.cummax() - 1.0
    bdd = bench / bench.cummax() - 1.0
    ax2.fill_between(dd.index, dd.values, 0, color="tomato", alpha=0.55, label="策略回撤")
    ax2.plot(bdd.index, bdd.values, lw=0.9, ls="--", color="gray", alpha=0.75, label="基准回撤")
    ax2.set_ylabel("回撤")
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(alpha=0.3)
    fig.tight_layout()

    png = OUT_DIR / f"{tag}_nav.png"
    fig.savefig(png, dpi=120)
    plt.close(fig)
    print(f"\n已保存: {OUT_DIR / (tag + '_nav.csv')}")
    print(f"已保存: {OUT_DIR / (tag + '_trades.csv')}")
    print(f"已保存: {png}")
