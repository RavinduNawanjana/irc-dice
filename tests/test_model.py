"""Validation tests: the model must reproduce DICE-2023 before any extension is trusted."""
import numpy as np
import pytest

from irc_dice import Scenario, run, world_one_region, world_identical, world_two_region
from irc_dice.scenarios import scenarios


@pytest.fixture(scope="module")
def dice():
    return run(world_one_region(), Scenario("DICE"))


def test_reproduces_dice2023_cost_benefit_optimum(dice):
    # DICE-2023 cost-benefit optimal path (GAMS results as reported in DICEModel.jl tests)
    assert dice["ECO2"][0] == pytest.approx(42.9, abs=0.051)
    assert dice["ECO2"][6] == pytest.approx(37.1, abs=0.051)
    assert dice["ECO2"][16] == pytest.approx(15.9, abs=0.051)
    for i, ref in [(2, 0.24), (4, 0.31), (6, 0.39), (8, 0.46), (16, 0.84)]:
        assert dice["MIU"][i, 0] == pytest.approx(ref, abs=0.0051)


def test_social_cost_of_carbon_2025(dice):
    # Barrage and Nordhaus (2024): optimal SCC of about $59 per tCO2 in 2025 (2019 USD)
    assert dice["SCC"][1, 0] == pytest.approx(59.07, abs=0.2)


def test_two_identical_regions_match_one_region(dice):
    two = run(world_identical(2), Scenario("DICE_2ID"))
    assert np.max(np.abs(two["ECO2"] - dice["ECO2"])) < 1e-3
    assert np.max(np.abs(two["TATM"] - dice["TATM"])) < 1e-4
    assert np.max(np.abs(two["MIU"][:, 0] - two["MIU"][:, 1])) < 1e-4


def test_scenario_ordering():
    sc = {s.name: s for s in scenarios()}
    W = world_two_region()
    uni, reg, fl = (run(W, sc[k]) for k in ("UNI", "REG", "FL"))
    # a higher EMDE cost of capital lowers welfare and EMDE abatement
    assert reg["utility"] < uni["utility"]
    assert reg["MIU"][6, 1] < uni["MIU"][6, 1]
    # first loss lowers the EMDE WACC and recovers part of the gap
    assert fl["WACC"][6] < reg["WACC"][6]
    assert reg["utility"] < fl["utility"] < uni["utility"]
