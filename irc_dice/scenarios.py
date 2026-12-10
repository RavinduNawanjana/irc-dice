"""Scenario definitions for the two-region IRC-DICE experiments."""
from __future__ import annotations

import numpy as np

from .model import Scenario
from .params import NT, YEARS, FinanceParams, IRCParams


def linear_to(start: float, end: float, year_end: int) -> np.ndarray:
    """Linear path from `start` in 2020 to `end` in `year_end`, constant afterwards."""
    w = np.clip((YEARS - 2020) / (year_end - 2020), 0, 1)
    return start + (end - start) * w


def scenarios(fin: FinanceParams | None = None, irc: IRCParams | None = None,
              temp_cap: float | None = None) -> list[Scenario]:
    fin = fin or FinanceParams()
    irc = irc or IRCParams()
    x0 = irc.x0
    suffix = "" if temp_cap is None else f"_T{temp_cap:g}"
    return [
        Scenario("UNI" + suffix, coc="none", temp_cap=temp_cap,
                 label="Uniform WACC (standard DICE assumption)"),
        Scenario("REG" + suffix, coc="fixed", temp_cap=temp_cap,
                 label="Regional WACC, EMDE spread fixed at 2020 level"),
        Scenario("CONV" + suffix, coc="path", spread_path=linear_to(fin.spread0, 0.0, 2050), temp_cap=temp_cap,
                 label="Imposed linear convergence of the spread by 2050"),
        Scenario("IRC_LOW" + suffix, coc="irc", x_mode="path",
                 x_path=linear_to(x0, x0 + 0.25 * (1 - x0), 2050), temp_cap=temp_cap,
                 label="IRC inputs close a quarter of their gap by 2050"),
        Scenario("IRC_HIGH" + suffix, coc="irc", x_mode="path",
                 x_path=linear_to(x0, 0.95, 2050), temp_cap=temp_cap,
                 label="IRC inputs reach 0.95 by 2050"),
        Scenario("FL" + suffix, coc="irc", x_mode="fixed", first_loss=True, temp_cap=temp_cap,
                 label="Optimal first-loss tranche, institutions unchanged"),
        Scenario("JOINT" + suffix, coc="irc", x_mode="optimal", first_loss=True, temp_cap=temp_cap,
                 label="Planner chooses carbon pricing, institution-building and first loss"),
    ]
