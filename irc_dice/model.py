"""DICE-2023 in Pyomo with a regional dimension and an endogenous EMDE cost of capital.

With one region and `coc="none"` the model reproduces DICE-2023 (Barrage and
Nordhaus 2024). The extension adds, for one region (EMDE by default):

* a country spread over the AE clean-energy WACC that can be zero, fixed,
  follow an imposed path, or fall with the Institutional Reinforcement Cycle
  (IRC) stock E;
* a first-loss concessional tranche (share phi of clean capital) that moves
  expected losses off private senior lenders;
* a capital-recovery multiplier that passes the blended WACC into the
  region's abatement cost.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field

import numpy as np
import pyomo.environ as pyo
from scipy.optimize import brentq

from .params import (NT, TSTEP, YEARS, GlobalParams, RegionData, FinanceParams,
                     IRCParams, derived)


# ---------------------------------------------------------------------------
# Scenario description

@dataclass
class Scenario:
    name: str = "DICE"
    coc: str = "none"              # none | fixed | path | irc
    spread_path: np.ndarray | None = None   # used when coc == "path"
    x_mode: str = "fixed"          # fixed | path | optimal   (IRC input index X)
    x_path: np.ndarray | None = None        # used when x_mode == "path"
    first_loss: bool = False       # allow the planner to choose the first-loss share
    temp_cap: float | None = None  # upper bound on atmospheric warming (deg C)
    coc_region: str = "EMDE"
    label: str = ""


def _put(m, name, comp):
    """Attach a component, replacing any default of the same name."""
    if hasattr(m, name):
        m.del_component(name)
    m.add_component(name, comp)


def crf(r, n):
    return r / (1 - (1 + r) ** (-n))


def find_ipopt() -> str:
    for cand in (shutil.which("ipopt"), os.path.expanduser("~/.idaes/bin/ipopt")):
        if cand and os.path.exists(cand):
            return cand
    raise RuntimeError("IPOPT not found. Install with `conda install -c conda-forge ipopt` "
                       "or `pip install idaes-pse && idaes get-extensions`.")


# ---------------------------------------------------------------------------
# Forward simulation (used only to build a consistent starting point)

def _alpha_from_irf(target, g):
    def f(a):
        s = sum(a * es * tau * (1 - np.exp(-100 / (a * tau))) for es, tau in zip(g.emshare, g.tau))
        return s - target
    return brentq(f, 0.1, 100.0)


def simulate(regions, g, d, miu=None, srate=0.25):
    """Simulate DICE forward for given control paths. Returns a dict of paths."""
    R = len(regions)
    if miu is None:
        miu = np.clip(0.05 + 0.03 * np.arange(NT), 0, None)
        miu = np.minimum(miu, d["miuup"])
    out = {k: np.zeros((NT, R)) for k in ["K", "YG", "DF", "AB", "Y", "I", "C", "E", "FG"]}
    glob = {k: np.zeros(NT) for k in ["ECO2", "CCA", "MAT", "FORC", "TB1", "TB2", "TATM",
                                      "IRF", "ALPHA", "CACC"]}
    res = np.zeros((NT, 4))
    for t in range(NT):
        for j, r in enumerate(regions):
            rd = d["regions"][r.name]
            if t == 0:
                out["K"][t, j] = r.k0
                out["FG"][t, j] = r.f_ghgabate2020
            else:
                out["K"][t, j] = (1 - g.dk) ** TSTEP * out["K"][t - 1, j] + TSTEP * out["I"][t - 1, j]
                out["FG"][t, j] = g.fcoef2 * out["FG"][t - 1, j] + g.fcoef1 * rd["co2e_ghgabateb"][t - 1] * (1 - miu[t - 1])
            out["YG"][t, j] = rd["al"][t] * (r.pop[t] / 1000) ** (1 - g.gamma) * out["K"][t, j] ** g.gamma
        if t == 0:
            glob["CCA"][t] = g.cumemiss0
            glob["MAT"][t] = g.mat0
            glob["TATM"][t] = g.tatm0
            glob["TB1"][t], glob["TB2"][t] = g.tbox10, g.tbox20
            res[t] = g.res0
        eco2 = sum((d["regions"][r.name]["sigma"][t] * out["YG"][t, j] + d["regions"][r.name]["eland"][t]) * (1 - miu[t])
                   for j, r in enumerate(regions))
        glob["ECO2"][t] = eco2
        if t > 0:
            glob["CCA"][t] = glob["CCA"][t - 1] + glob["ECO2"][t - 1] * (TSTEP / 3.666)
            # alpha from previous-period state (approximation for initialisation only)
            cacc_prev = glob["CACC"][t - 1]
            a = _alpha_from_irf(g.irf0 + g.irc * cacc_prev + g.irt * glob["TATM"][t - 1], g)
            glob["ALPHA"][t] = a
            for k in range(4):
                tk = g.tau[k] * a
                res[t, k] = g.emshare[k] * tk * (eco2 / 3.667) * (1 - np.exp(-TSTEP / tk)) + res[t - 1, k] * np.exp(-TSTEP / tk)
            glob["MAT"][t] = g.mateq + res[t].sum()
        glob["CACC"][t] = glob["CCA"][t] - (glob["MAT"][t] - g.mateq)
        glob["FORC"][t] = g.fco22x * np.log(glob["MAT"][t] / g.mateq) / np.log(2) + d["f_misc"][t] + out["FG"][t].sum()
        if t > 0:
            glob["TB1"][t] = glob["TB1"][t - 1] * np.exp(-TSTEP / g.d1) + g.teq1 * glob["FORC"][t] * (1 - np.exp(-TSTEP / g.d1))
            glob["TB2"][t] = glob["TB2"][t - 1] * np.exp(-TSTEP / g.d2) + g.teq2 * glob["FORC"][t] * (1 - np.exp(-TSTEP / g.d2))
            glob["TATM"][t] = glob["TB1"][t] + glob["TB2"][t]
        glob["IRF"][t] = g.irf0 + g.irc * glob["CACC"][t] + g.irt * glob["TATM"][t]
        if t == 0:
            glob["ALPHA"][t] = _alpha_from_irf(glob["IRF"][t], g)
        for j, r in enumerate(regions):
            rd = d["regions"][r.name]
            out["DF"][t, j] = r.a2 * glob["TATM"][t] ** 2
            out["AB"][t, j] = out["YG"][t, j] * rd["cost1tot"][t] * miu[t] ** g.expcost2
            out["Y"][t, j] = out["YG"][t, j] * (1 - out["DF"][t, j]) - out["AB"][t, j]
            out["I"][t, j] = srate * out["Y"][t, j]
            out["C"][t, j] = out["Y"][t, j] - out["I"][t, j]
            out["E"][t, j] = (rd["sigma"][t] * out["YG"][t, j] + rd["eland"][t]) * (1 - miu[t])
    return out, glob, res, miu


# ---------------------------------------------------------------------------
# Model

def build_model(regions: list[RegionData], scen: Scenario | None = None,
                g: GlobalParams | None = None, fin: FinanceParams | None = None,
                irc: IRCParams | None = None):
    scen = scen or Scenario()
    g = g or GlobalParams()
    fin = fin or FinanceParams()
    irc = irc or IRCParams()
    d = derived(g, regions)
    names = [r.name for r in regions]
    reg = {r.name: r for r in regions}
    wmean = np.mean([r.weight for r in regions])

    m = pyo.ConcreteModel(scen.name)
    m.T = pyo.RangeSet(1, NT)
    m.R = pyo.Set(initialize=names, ordered=True)
    T1 = 1

    def rd(r, key, t):
        return float(d["regions"][r][key][t - 1])

    def pop(r, t):
        return float(reg[r].pop[t - 1])

    # --- variables -------------------------------------------------------
    m.MIU = pyo.Var(m.T, m.R, bounds=lambda m, t, r: (0.0, float(d["miuup"][t - 1])))
    m.S = pyo.Var(m.T, m.R, bounds=(0.0, 1.0))
    m.K = pyo.Var(m.T, m.R, bounds=(1.0, None))
    m.I = pyo.Var(m.T, m.R, bounds=(0.0, None))
    m.YGROSS = pyo.Var(m.T, m.R, bounds=(0.0, None))
    m.DAMFRAC = pyo.Var(m.T, m.R, bounds=(0.0, 1.0))
    m.ABATE = pyo.Var(m.T, m.R, bounds=(0.0, None))
    m.Y = pyo.Var(m.T, m.R, bounds=(0.0, None))
    m.C = pyo.Var(m.T, m.R, bounds=(2.0, None))
    m.ECO2_R = pyo.Var(m.T, m.R)
    m.FGHG = pyo.Var(m.T, m.R)
    m.PERIODU = pyo.Var(m.T, m.R)

    m.ECO2 = pyo.Var(m.T)
    m.CCATOT = pyo.Var(m.T, bounds=(0.0, None))
    m.RES = pyo.Var(m.T, range(4))
    m.MAT = pyo.Var(m.T, bounds=(10.0, None))
    m.CACC = pyo.Var(m.T, bounds=(0.0, None))
    m.FORC = pyo.Var(m.T)
    m.TB1 = pyo.Var(m.T)
    m.TB2 = pyo.Var(m.T)
    m.TATM = pyo.Var(m.T, bounds=(0.5, 20.0))
    m.IRFT = pyo.Var(m.T, bounds=(0.0, None))
    m.ALPHA = pyo.Var(m.T, bounds=(0.1, 100.0))

    # --- cost of capital block ----------------------------------------------
    cr = scen.coc_region if scen.coc != "none" else None
    crf_ae = crf(fin.r_ae, fin.life)
    n_life = fin.life
    m.MULT = pyo.Expression(m.T, m.R, rule=lambda m, t, r: 1.0)
    m.DONOR = pyo.Expression(m.T, rule=lambda m, t: 0.0)
    m.INST = pyo.Expression(m.T, rule=lambda m, t: 0.0)
    m.SPREAD = pyo.Expression(m.T, rule=lambda m, t: 0.0)
    m.WACC = pyo.Expression(m.T, rule=lambda m, t: fin.r_ae)

    if cr is not None:
        if scen.coc == "fixed":
            spread = {t: fin.spread0 for t in m.T}
            _put(m, "SPREAD", pyo.Expression(m.T, rule=lambda m, t: spread[t]))
        elif scen.coc == "path":
            sp = np.asarray(scen.spread_path, dtype=float)
            _put(m, "SPREAD", pyo.Expression(m.T, rule=lambda m, t: float(sp[t - 1])))
        elif scen.coc == "irc":
            x0 = irc.x0
            if scen.x_mode == "optimal":
                m.X = pyo.Var(m.T, bounds=(x0, 1.0), initialize=x0)
                m.x_first = pyo.Constraint(expr=m.X[1] == x0)
                m.x_step = pyo.Constraint(pyo.RangeSet(2, NT), rule=lambda m, t: m.X[t] - m.X[t - 1] <= irc.x_step_max)
            else:
                xp = np.full(NT, x0) if scen.x_mode == "fixed" else np.asarray(scen.x_path, dtype=float)
                m.X = pyo.Param(m.T, initialize={t: float(xp[t - 1]) for t in m.T}, mutable=False)
            a = (1 - irc.delta) ** TSTEP
            inflow = (1 - a) / irc.delta          # exact accumulation of a constant flow over 5 years
            m.E = pyo.Var(m.T, bounds=(0.0, None), initialize=irc.e0)
            m.e_first = pyo.Constraint(expr=m.E[1] == irc.e0)
            m.e_law = pyo.Constraint(pyo.RangeSet(2, NT), rule=lambda m, t:
                                     m.E[t] == a * m.E[t - 1] + irc.gamma * m.X[t - 1] ** irc.theta * inflow)
            lam = irc.lam
            _put(m, "SPREAD", pyo.Expression(m.T, rule=lambda m, t: fin.spread0 * pyo.exp(-lam * (m.E[t] - irc.e0))))
            _put(m, "INST", pyo.Expression(m.T, rule=lambda m, t:
                                    irc.inst_cost_full * ((m.X[t] - x0) / (1 - x0)) ** 2 * m.YGROSS[t, cr]))
        # expected lifetime loss on clean-energy principal implied by the spread
        _put(m, "MLOSS", pyo.Expression(m.T, rule=lambda m, t: m.SPREAD[t] * fin.duration / fin.kappa))
        if scen.first_loss:
            m.PHI = pyo.Var(m.T, bounds=(0.0, fin.fl_max), initialize=0.0)
            m.phi_cap = pyo.Constraint(m.T, rule=lambda m, t:
                                       m.PHI[t] <= -np.log(1 - fin.fl_uplift_cap) * m.MLOSS[t])
            _put(m, "SENIOR", pyo.Expression(m.T, rule=lambda m, t: pyo.exp(-m.PHI[t] / m.MLOSS[t])))
        else:
            _put(m, "SENIOR", pyo.Expression(m.T, rule=lambda m, t: 1.0))
        _put(m, "WACC", pyo.Expression(m.T, rule=lambda m, t: fin.r_ae + m.SPREAD[t] * m.SENIOR[t]))
        _put(m, "CRF", pyo.Expression(m.T, rule=lambda m, t: m.WACC[t] / (1 - (1 + m.WACC[t]) ** (-n_life))))

        def mult_rule(m, t, r):
            if r != cr:
                return 1.0
            return 1.0 + fin.s_k * (m.CRF[t] / crf_ae - 1.0)
        _put(m, "MULT", pyo.Expression(m.T, m.R, rule=mult_rule))
        if scen.first_loss:
            # expected losses absorbed by the concessional tranche, paid by the funder
            _put(m, "DONOR", pyo.Expression(m.T, rule=lambda m, t:
                                     fin.s_k * m.ABATE[t, cr] / m.CRF[t]
                                     * (m.SPREAD[t] / fin.kappa) * (1 - m.SENIOR[t])))

    funder = {}
    if cr is not None:
        funder = {"DONOR": fin.fl_funder, "INST": irc.inst_funder}

    # --- climate --------------------------------------------------------------
    def res_rule(m, t, k):
        if t == T1:
            return m.RES[t, k] == g.res0[k]
        tk = g.tau[k] * m.ALPHA[t]
        return m.RES[t, k] == g.emshare[k] * tk * (m.ECO2[t] / 3.667) * (1 - pyo.exp(-TSTEP / tk)) \
            + m.RES[t - 1, k] * pyo.exp(-TSTEP / tk)
    m.res_eq = pyo.Constraint(m.T, range(4), rule=res_rule)
    m.mat_eq = pyo.Constraint(m.T, rule=lambda m, t: m.MAT[t] == (g.mat0 if t == T1 else
                              g.mateq + sum(m.RES[t, k] for k in range(4))))
    m.cacc_eq = pyo.Constraint(m.T, rule=lambda m, t: m.CACC[t] == m.CCATOT[t] - (m.MAT[t] - g.mateq))
    m.forc_eq = pyo.Constraint(m.T, rule=lambda m, t: m.FORC[t] == g.fco22x * pyo.log(m.MAT[t] / g.mateq) / np.log(2)
                               + float(d["f_misc"][t - 1]) + sum(m.FGHG[t, r] for r in m.R))
    m.tb1_eq = pyo.Constraint(m.T, rule=lambda m, t: m.TB1[t] == (g.tbox10 if t == T1 else
                              m.TB1[t - 1] * np.exp(-TSTEP / g.d1) + g.teq1 * m.FORC[t] * (1 - np.exp(-TSTEP / g.d1))))
    m.tb2_eq = pyo.Constraint(m.T, rule=lambda m, t: m.TB2[t] == (g.tbox20 if t == T1 else
                              m.TB2[t - 1] * np.exp(-TSTEP / g.d2) + g.teq2 * m.FORC[t] * (1 - np.exp(-TSTEP / g.d2))))
    m.tatm_eq = pyo.Constraint(m.T, rule=lambda m, t: m.TATM[t] == (g.tatm0 if t == T1 else m.TB1[t] + m.TB2[t]))
    if scen.temp_cap is not None:
        m.tcap = pyo.Constraint(m.T, rule=lambda m, t: m.TATM[t] <= scen.temp_cap if t > 1 else pyo.Constraint.Skip)

    def irf_lhs(m, t):
        return m.IRFT[t] == sum(m.ALPHA[t] * es * tau * (1 - pyo.exp(-100 / (m.ALPHA[t] * tau)))
                                for es, tau in zip(g.emshare, g.tau))
    m.irf_lhs = pyo.Constraint(m.T, rule=irf_lhs)
    m.irf_rhs = pyo.Constraint(m.T, rule=lambda m, t: m.IRFT[t] == g.irf0 + g.irc * m.CACC[t] + g.irt * m.TATM[t])

    # --- emissions ------------------------------------------------------------
    m.eco2r_eq = pyo.Constraint(m.T, m.R, rule=lambda m, t, r: m.ECO2_R[t, r] ==
                                (rd(r, "sigma", t) * m.YGROSS[t, r] + rd(r, "eland", t)) * (1 - m.MIU[t, r]))
    m.eco2_eq = pyo.Constraint(m.T, rule=lambda m, t: m.ECO2[t] == sum(m.ECO2_R[t, r] for r in m.R))
    m.fghg_eq = pyo.Constraint(m.T, m.R, rule=lambda m, t, r: m.FGHG[t, r] == (reg[r].f_ghgabate2020 if t == T1 else
                               g.fcoef2 * m.FGHG[t - 1, r] + g.fcoef1 * rd(r, "co2e_ghgabateb", t - 1) * (1 - m.MIU[t - 1, r])))
    m.cca_eq = pyo.Constraint(m.T, rule=lambda m, t: m.CCATOT[t] == (g.cumemiss0 if t == T1 else
                              m.CCATOT[t - 1] + m.ECO2[t - 1] * (TSTEP / 3.666)))

    # --- economy --------------------------------------------------------------
    m.yg_eq = pyo.Constraint(m.T, m.R, rule=lambda m, t, r: m.YGROSS[t, r] ==
                             rd(r, "al", t) * (pop(r, t) / 1000) ** (1 - g.gamma) * m.K[t, r] ** g.gamma)
    m.df_eq = pyo.Constraint(m.T, m.R, rule=lambda m, t, r: m.DAMFRAC[t, r] == reg[r].a2 * m.TATM[t] ** 2)
    m.ab_eq = pyo.Constraint(m.T, m.R, rule=lambda m, t, r: m.ABATE[t, r] ==
                             m.YGROSS[t, r] * rd(r, "cost1tot", t) * m.MULT[t, r] * m.MIU[t, r] ** g.expcost2)
    m.y_eq = pyo.Constraint(m.T, m.R, rule=lambda m, t, r: m.Y[t, r] ==
                            m.YGROSS[t, r] * (1 - m.DAMFRAC[t, r]) - m.ABATE[t, r])

    def c_rule(m, t, r):
        extra = 0.0
        for key, who in funder.items():
            if who == r:
                extra = extra + getattr(m, key)[t]
        return m.C[t, r] == m.Y[t, r] - m.I[t, r] - extra
    m.c_eq = pyo.Constraint(m.T, m.R, rule=c_rule)
    m.i_eq = pyo.Constraint(m.T, m.R, rule=lambda m, t, r: m.I[t, r] == m.S[t, r] * m.Y[t, r])
    m.k0_eq = pyo.Constraint(m.R, rule=lambda m, r: m.K[T1, r] == reg[r].k0)
    m.k_eq = pyo.Constraint(pyo.RangeSet(2, NT), m.R, rule=lambda m, t, r:
                            m.K[t, r] <= (1 - g.dk) ** TSTEP * m.K[t - 1, r] + TSTEP * m.I[t - 1, r])
    m.sfix = pyo.Constraint(pyo.RangeSet(38, NT), m.R, rule=lambda m, t, r: m.S[t, r] == g.srate_terminal)
    m.cpc_lb = pyo.Constraint(m.T, m.R, rule=lambda m, t, r: 1000 * m.C[t, r] / pop(r, t) >= 0.01)

    # --- welfare --------------------------------------------------------------
    eta = g.elasmu
    m.u_eq = pyo.Constraint(m.T, m.R, rule=lambda m, t, r: m.PERIODU[t, r] ==
                            ((m.C[t, r] * 1000 / pop(r, t)) ** (1 - eta) - 1) / (1 - eta) - 1)
    m.UTILITY = pyo.Objective(expr=TSTEP * g.scale1 * sum(
        m.PERIODU[t, r] * pop(r, t) * float(d["rr"][t - 1]) * reg[r].weight / wmean
        for t in m.T for r in m.R) + g.scale2, sense=pyo.maximize)

    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    m._meta = dict(scen=scen, g=g, fin=fin, irc=irc, d=d, names=names, regions=regions, coc_region=cr)
    _initialise(m, regions, g, d)
    return m


def _initialise(m, regions, g, d):
    out, glob, res, miu = simulate(regions, g, d)
    for t in m.T:
        i = t - 1
        for j, r in enumerate(m._meta["names"]):
            m.MIU[t, r].value = miu[i]
            m.S[t, r].value = 0.25
            m.K[t, r].value = max(out["K"][i, j], 1.0)
            m.I[t, r].value = out["I"][i, j]
            m.YGROSS[t, r].value = out["YG"][i, j]
            m.DAMFRAC[t, r].value = min(out["DF"][i, j], 0.99)
            m.ABATE[t, r].value = out["AB"][i, j]
            m.Y[t, r].value = out["Y"][i, j]
            m.C[t, r].value = max(out["C"][i, j], 2.5)
            m.ECO2_R[t, r].value = out["E"][i, j]
            m.FGHG[t, r].value = out["FG"][i, j]
            cpc = 1000 * m.C[t, r].value / regions[j].pop[i]
            m.PERIODU[t, r].value = (cpc ** (1 - g.elasmu) - 1) / (1 - g.elasmu) - 1
        m.ECO2[t].value = glob["ECO2"][i]
        m.CCATOT[t].value = glob["CCA"][i]
        for k in range(4):
            m.RES[t, k].value = res[i, k]
        m.MAT[t].value = glob["MAT"][i]
        m.CACC[t].value = max(glob["CACC"][i], 0.0)
        m.FORC[t].value = glob["FORC"][i]
        m.TB1[t].value = glob["TB1"][i]
        m.TB2[t].value = glob["TB2"][i]
        m.TATM[t].value = min(max(glob["TATM"][i], 0.5), 19.0)
        m.IRFT[t].value = glob["IRF"][i]
        m.ALPHA[t].value = glob["ALPHA"][i]


# ---------------------------------------------------------------------------
# Solve and extract

def solve(m, tee=False, max_iter=5000):
    opt = pyo.SolverFactory("ipopt", executable=find_ipopt())
    opt.options.update({"max_iter": max_iter, "tol": 1e-8, "acceptable_tol": 1e-6,
                        "print_level": 5 if tee else 0,
                        "linear_solver": "mumps"})
    res = opt.solve(m, tee=tee, load_solutions=False)
    ok = str(res.solver.termination_condition) in ("optimal", "locallyOptimal")
    acceptable = "Acceptable" in str(res.solver.message) if res.solver.message else False
    if ok or acceptable:
        m.solutions.load_from(res)
    return ok or acceptable, str(res.solver.termination_condition)


def results(m) -> dict:
    meta = m._meta
    names = meta["names"]
    d = meta["d"]
    g = meta["g"]
    v = lambda x: np.array([pyo.value(x[t]) for t in m.T])
    vr = lambda x: np.array([[pyo.value(x[t, r]) for r in names] for t in m.T])
    out = dict(name=meta["scen"].name, label=meta["scen"].label, years=YEARS.copy(), regions=names,
               utility=pyo.value(m.UTILITY),
               MIU=vr(m.MIU), S=vr(m.S), K=vr(m.K), Y=vr(m.Y), YGROSS=vr(m.YGROSS), C=vr(m.C),
               ABATE=vr(m.ABATE), DAMFRAC=vr(m.DAMFRAC), ECO2_R=vr(m.ECO2_R),
               ECO2=v(m.ECO2), TATM=v(m.TATM), MAT=v(m.MAT), MULT=vr(m.MULT),
               SPREAD=v(m.SPREAD), WACC=v(m.WACC), DONOR=v(m.DONOR), INST=v(m.INST))
    out["CPC"] = 1000 * out["C"] / np.array([[r.pop[t] for r in meta["regions"]] for t in range(NT)])
    out["CPRICE"] = (d["pback"][:, None] * out["MULT"] * np.maximum(out["MIU"], 0) ** (g.expcost2 - 1))
    out["E"] = v(m.E) if hasattr(m, "E") else np.full(NT, np.nan)
    out["X"] = v(m.X) if hasattr(m, "X") else np.full(NT, np.nan)
    out["PHI"] = v(m.PHI) if hasattr(m, "PHI") else np.zeros(NT)
    # social cost of carbon in each region's consumption numeraire (2019 USD per tCO2)
    try:
        out["SCC"] = np.array([[-1000 * m.dual[m.eco2_eq[t]] / (1e-5 + m.dual[m.c_eq[t, r]]) for r in names]
                               for t in m.T])
    except KeyError:
        out["SCC"] = np.full((NT, len(names)), np.nan)
    return out


def run(regions, scen=None, tee=False, **kw):
    m = build_model(regions, scen, **kw)
    ok, status = solve(m, tee=tee)
    if not ok:
        raise RuntimeError(f"Scenario {scen.name if scen else 'DICE'} did not solve: {status}")
    return results(m)
