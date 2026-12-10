"""Parameters for DICE-2023 and the two-region IRC-DICE extension.

DICE-2023 values follow Barrage and Nordhaus (2024, PNAS) and the DICE-2023
GAMS code (DICE2023-b-4-3-10.gms), as transcribed in the MIT-licensed
DICEModel.jl package (Lobianco). Regional data for the two-region split
aggregate the 12-region RICE2023 calibration distributed with DICEModel.jl.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

TSTEP = 5
NT = 81
YEARS = 2020 + TSTEP * np.arange(NT)


@dataclass
class RegionData:
    name: str
    pop: np.ndarray            # population path (millions), length NT
    q1: float                  # gross output 2020 (trillion 2019 USD)
    k0: float                  # capital 2020 (trillion 2019 USD)
    e1: float                  # industrial CO2 2020 (GtCO2/yr)
    eland0: float              # land-use CO2 2015 (GtCO2/yr)
    a2: float                  # quadratic damage coefficient
    f_ghgabate2020: float      # abatable non-CO2 forcing 2020
    eco2eghgb2020: float       # abatable non-CO2 emissions 2020 (GtCO2e)
    eco2eghgb2100: float       # abatable non-CO2 emissions 2100 (GtCO2e)
    weight: float = 1.0        # welfare weight (utilitarian over people)
    al1: float | None = None   # initial TFP; if None it is calibrated so that Y(2020) = q1


@dataclass
class GlobalParams:
    # production and preferences
    gamma: float = 0.3
    dk: float = 0.1
    ga1: float = 0.066
    dela: float = 0.0015
    elasmu: float = 0.95
    prstp: float = 0.001
    betaclim: float = 0.5
    pi_val: float = 0.05
    siggc1: float = 0.01
    # emissions intensity
    gsigma1: float = -0.015
    delgsig: float = 0.96
    asymgsig: float = -0.005
    miu1: float = 0.05
    cumemiss0: float = 633.5
    deland: float = 0.1
    emissrat2020: float = 1.4
    emissrat2100: float = 1.21
    fcoef1: float = 0.00955
    fcoef2: float = 0.861
    f_misc2020: float = -0.054
    f_misc2100: float = 0.265
    # abatement
    expcost2: float = 2.6
    pback2050: float = 515.0
    delmiumax: float = 0.12
    limmiu2070: float = 1.0
    limmiu2120: float = 1.1
    limmiu2200: float = 1.05
    limmiu2300: float = 1.0
    # DFAIR carbon cycle and climate
    emshare: tuple = (0.2173, 0.224, 0.2824, 0.2763)
    tau: tuple = (1_000_000.0, 394.4, 36.53, 4.304)
    teq1: float = 0.324
    teq2: float = 0.44
    d1: float = 236.0
    d2: float = 4.07
    irf0: float = 32.4
    irc: float = 0.019
    irt: float = 4.165
    fco22x: float = 3.93
    mat0: float = 886.5128014
    res0: tuple = (150.093, 102.698, 39.534, 6.1865)
    mateq: float = 588.0
    tbox10: float = 0.1477
    tbox20: float = 1.099454
    tatm0: float = 1.247154
    # objective scaling (DICE-2023)
    scale1: float = 0.00891061
    scale2: float = -6275.91
    srate_terminal: float = 0.28      # savings fixed from period 38 (as in DICE-2023)


def population_path(pop1: float, popadj: float, popasym: float) -> np.ndarray:
    l = np.empty(NT)
    l[0] = pop1
    for t in range(1, NT):
        l[t] = l[t - 1] * (popasym / l[t - 1]) ** popadj
    return l


def derived(g: GlobalParams, regions: list[RegionData]) -> dict:
    """Exogenous paths computed outside the optimisation, following DICE-2023."""
    times = TSTEP * np.arange(NT)
    tt = np.arange(NT)
    rartp = np.exp(g.prstp + g.betaclim * g.pi_val) - 1
    varpcc = np.minimum(g.siggc1 ** 2 * times, g.siggc1 ** 2 * TSTEP * 47)
    rprecaut = -0.5 * varpcc * g.elasmu ** 2
    rr1 = 1 / (1 + rartp) ** times
    rr = rr1 * (1 + rprecaut) ** (-times)

    ga = g.ga1 * np.exp(-g.dela * times)
    gsig = np.minimum(g.gsigma1 * g.delgsig ** tt, g.asymgsig)
    pback = np.where(tt < 7,
                     g.pback2050 * np.exp(-TSTEP * 0.01 * (tt - 6)),
                     g.pback2050 * np.exp(-TSTEP * 0.001 * (tt - 6)))
    emissrat = g.emissrat2020 + (g.emissrat2100 - g.emissrat2020) * np.minimum(1, tt / 16)
    f_misc = g.f_misc2020 + (g.f_misc2100 - g.f_misc2020) * np.minimum(1, tt / 16)

    miuup = np.empty(NT)
    for i in range(NT):
        ti = i + 1
        if ti == 1:
            miuup[i] = 0.05
        elif ti == 2:
            miuup[i] = 0.10
        elif ti < 9:
            miuup[i] = g.delmiumax * (ti - 1)
        elif ti < 12:
            miuup[i] = 0.85 + 0.05 * (ti - 8)
        elif ti < 21:
            miuup[i] = g.limmiu2070
        elif ti < 38:
            miuup[i] = g.limmiu2120
        elif ti < 58:
            miuup[i] = g.limmiu2200
        else:
            miuup[i] = g.limmiu2300

    out = dict(times=times, rr=rr, rartp=rartp, pback=pback, f_misc=f_misc,
               miuup=miuup, emissrat=emissrat, regions={})
    for r in regions:
        # TFP calibrated so that gross output in 2020 equals q1
        al1 = r.al1 if r.al1 is not None else r.q1 / ((r.pop[0] / 1000) ** (1 - g.gamma) * r.k0 ** g.gamma)
        al = np.empty(NT)
        al[0] = al1
        for t in range(1, NT):
            al[t] = al[t - 1] / (1 - ga[t - 1])
        sig1 = r.e1 / (r.q1 * (1 - g.miu1))
        sigma = np.empty(NT)
        sigma[0] = sig1
        for t in range(1, NT):
            sigma[t] = sigma[t - 1] * np.exp(TSTEP * gsig[t - 1])
        sigmatot = sigma * emissrat
        cost1tot = pback * sigmatot / g.expcost2 / 1000
        eland = r.eland0 * (1 - g.deland) ** tt
        co2e_ghgabateb = r.eco2eghgb2020 + (r.eco2eghgb2100 - r.eco2eghgb2020) * np.minimum(1, tt / 16)
        out["regions"][r.name] = dict(al=al, sigma=sigma, cost1tot=cost1tot,
                                      eland=eland, co2e_ghgabateb=co2e_ghgabateb)
    return out


# ---------------------------------------------------------------------------
# Region sets

def world_one_region() -> list[RegionData]:
    return [RegionData("World", population_path(7752.9, 0.145, 10825), 135.7, 295.0,
                       37.56, 5.9, 0.003467, 0.518, 9.96, 15.5, al1=5.84)]


def world_identical(n: int = 2) -> list[RegionData]:
    """The world split into n identical regions (validation check)."""
    return [RegionData(f"R{i+1}", population_path(7752.9 / n, 0.145, 10825 / n), 135.7 / n,
                       295.0 / n, 37.56 / n, 5.9 / n, 0.003467, 0.518 / n, 9.96 / n, 15.5 / n, al1=5.84)
            for i in range(n)]


# RICE2023 12-region calibration (DICEModel.jl, MIT licence)
_RICE = dict(
    regions=["USA", "EUS", "JPN", "OHI", "RUS", "EEC", "CHN", "IND", "MDE", "SSA", "LAA", "ROW"],
    pop1=[321, 320, 128, 244, 145, 149, 1407, 1310, 407, 930, 615, 1369],
    popadj=[0.08, 0.03, 0.03, 0.06, 0.03, 0.03, 0.03, 0.2, 0.15, 0.2, 0.2, 0.2],
    popasym=[500, 360, 160, 370, 170, 170, 1500, 2100, 600, 1800, 1000, 2100],
    q1=[21.7, 16.4, 6.1, 12.0, 4.6, 3.5, 23.6, 9.6, 10.4, 4.2, 10.7, 13.1],
    k0=[43.3, 37.8, 16.8, 27.9, 7.3, 6.3, 64.7, 18.0, 18.2, 7.3, 22.8, 24.6],
    e1=[5.71, 2.40, 1.30, 2.62, 1.89, 0.93, 11.30, 2.61, 3.01, 0.89, 1.98, 2.92],
    eland0=[0, 0, 0, 0, 0, 0, 0.4, 0, 0, 0, 0, 5.5],
    a2=[0.002709] * 7 + [0.004064, 0.004064, 0.005419, 0.005419, 0.005419],
)

# Advanced economies plus China (IEA reports EMDE cost-of-capital figures excluding China)
ADVANCED = ["USA", "EUS", "JPN", "OHI", "CHN"]
EMDE = ["RUS", "EEC", "IND", "MDE", "SSA", "LAA", "ROW"]


def world_two_region() -> list[RegionData]:
    """Advanced economies + China (AE) and emerging and developing economies (EMDE)."""
    idx = {r: i for i, r in enumerate(_RICE["regions"])}
    e_tot = sum(_RICE["e1"])
    out = []
    for name, members in (("AE", ADVANCED), ("EMDE", EMDE)):
        ii = [idx[m] for m in members]
        pop = sum(population_path(_RICE["pop1"][i], _RICE["popadj"][i], _RICE["popasym"][i]) for i in ii)
        q1 = sum(_RICE["q1"][i] for i in ii)
        a2 = sum(_RICE["a2"][i] * _RICE["q1"][i] for i in ii) / q1
        e1 = sum(_RICE["e1"][i] for i in ii)
        share = e1 / e_tot          # non-CO2 abatable gases allocated in proportion to CO2
        out.append(RegionData(name, pop, q1, sum(_RICE["k0"][i] for i in ii), e1,
                              sum(_RICE["eland0"][i] for i in ii), a2,
                              0.518 * share, 9.96 * share, 15.5 * share))
    return out


# ---------------------------------------------------------------------------
# Cost of capital and IRC parameters (illustrative calibration; see README)

@dataclass
class FinanceParams:
    r_ae: float = 0.05            # AE real WACC for clean energy (IEA WEO 2024: 4-7%; IRENA 2023)
    spread0: float = 0.05         # EMDE country spread in 2020 (EMDE WACC 10%, about 2x AE; IEA 2024)
    life: float = 25.0            # asset life (years) for the capital recovery factor
    s_k: float = 0.70             # capital share of abatement cost (fit to IRENA 2023 LCOE sensitivity)
    kappa: float = 2.5            # private pricing markup over expected loss
    duration: float = 10.0        # effective duration converting lifetime loss to an annual spread
    fl_max: float = 0.30          # upper bound on the first-loss share
    fl_uplift_cap: float = 0.5    # first loss can at most halve the senior spread (rating-uplift cap)
    fl_funder: str = "AE"         # region whose consumption pays expected first-loss losses


@dataclass
class IRCParams:
    delta: float = 0.15           # institutional depreciation (per year)
    gamma: float = 0.5            # catalytic multiplier
    theta: float = 0.5            # synergy elasticity
    e0_norm: float = 0.643        # starting effectiveness as a share of its maximum (survey CFA mean)
    inputs0: tuple = (0.850, 0.766, 0.765, 0.828)   # starting I, P, B, T (survey profile, see irc.py)
    halving_share: float = 0.5    # share of the country spread removed when E reaches its maximum
    x_step_max: float = 0.05      # max rise in the input index X per 5-year period
    inst_cost_full: float = 0.005  # annual cost (share of EMDE output) of holding X at 1
    inst_funder: str = "AE"

    @property
    def emax(self) -> float:
        return self.gamma / self.delta

    @property
    def e0(self) -> float:
        return self.e0_norm * self.emax

    @property
    def x0(self) -> float:
        return float(np.prod(self.inputs0))

    @property
    def lam(self) -> float:
        """Semi-elasticity of the spread with respect to E, set so that E = Emax removes
        `halving_share` of the 2020 spread."""
        return -np.log(1 - self.halving_share) / (self.emax - self.e0)
