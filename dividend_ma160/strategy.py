"""策略核心规则：MA160 滞回区间状态机、防守资产配置与独立整手分配。"""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

DEFENSE_WEIGHTS_MAP = {
    "70B_30G": {"511260": 0.70, "518880": 0.30},
    "BOND10":  {"511260": 1.00},
    "CASH":    {},
}


@dataclass(frozen=True)
class Params:
    main_code: str = "512890"
    ma_window: int = 160
    upper_mult: float = 1.08
    defense_mode: str = "70B_30G"
    commission: float = 0.0001
    slippage: float = 0.0005
    transfer_fee: float = 0.0000487
    div_settle_days: int = 1

    @property
    def defense_weights(self) -> dict:
        if self.defense_mode not in DEFENSE_WEIGHTS_MAP:
            raise ValueError(f"无效的 defense_mode: {self.defense_mode}，可选: {list(DEFENSE_WEIGHTS_MAP)}")
        return dict(DEFENSE_WEIGHTS_MAP[self.defense_mode])

    @property
    def buy_cost_factor(self) -> float:
        return (1.0 + self.slippage) * (1.0 + self.commission + self.transfer_fee)

    @property
    def sell_net_factor(self) -> float:
        return (1.0 - self.slippage) * (1.0 - self.commission - self.transfer_fee)


def replay_ma_signal(closes, ma_window: int = 160, upper_mult: float = 1.08):
    """逐日回放 MA160 滞回带状态机，返回 (hold_main_bool_array, ma_array)。

    规则：
    - 空仓红利时，收盘价 <= MA -> 切换为持仓红利
    - 持仓红利时，收盘价 >= upper_mult * MA -> 切换为空仓红利（切入防守）
    - 缓冲带内（MA < 收盘价 < upper_mult * MA）维持上一状态不变
    """
    prices = pd.Series(closes, dtype=float)
    ma = prices.rolling(ma_window, min_periods=ma_window).mean().values
    hold_arr = np.zeros(len(prices), dtype=bool)
    holding = False
    for i, (p, m) in enumerate(zip(prices.values, ma)):
        if math.isnan(m):
            continue
        if not holding and p <= m:
            holding = True
        elif holding and p >= upper_mult * m:
            holding = False
        hold_arr[i] = holding
    return hold_arr, ma


def target_for_state(hold_main: bool, params: Params):
    """返回 (state_key, target_weights)。"""
    if hold_main:
        return "MAIN", {params.main_code: 1.0}
    return f"DEF:{params.defense_mode}", params.defense_weights


def plan_lot_allocation(total_capital: float, target_weights: dict,
                        raw_prices: dict, cost_factor: float):
    """独立整手分配：各目标资产分别按 total_capital * weight 向下取整至 100 份，余款留现金。

    严禁把买不了整手的国债余款顺手转给黄金，避免小资金账户配比失真。
    """
    alloc = {}
    used_cost = 0.0
    for code, w in target_weights.items():
        if w <= 0:
            continue
        px = float(raw_prices[code])
        budget = total_capital * w
        shares = int(budget / (100.0 * px * cost_factor)) * 100
        est_mv = shares * px
        est_cost = shares * px * cost_factor
        used_cost += est_cost
        alloc[code] = {
            "target_w": w,
            "price": px,
            "shares": shares,
            "est_mv": est_mv,
            "actual_w": est_mv / total_capital if total_capital > 0 else 0.0,
        }
    rem_cash = max(0.0, total_capital - used_cost)
    return alloc, rem_cash
