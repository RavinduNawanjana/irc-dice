"""IRC-DICE: a two-region DICE-2023 model with an institution-driven cost of capital."""
from .params import (GlobalParams, FinanceParams, IRCParams, RegionData, YEARS, NT,
                     world_one_region, world_identical, world_two_region)
from .model import Scenario, build_model, solve, results, run

__version__ = "0.1.0"
