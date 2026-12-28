"""Run the experiments, save tables and draw the figures."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from .model import Scenario, run
from .params import (YEARS, FinanceParams, IRCParams, world_identical, world_one_region,
                     world_two_region)
from .scenarios import scenarios

# Line styles repeat the color coding, so the figures also read in grayscale.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), "-"]
INK, INK2 = "#191919", "#666666"
SCEN_ORDER = ["UNI", "REG", "CONV", "IRC_LOW", "IRC_HIGH", "FL", "JOINT"]

# DICE-2023 cost-benefit optimal benchmarks (DICEModel.jl test suite, GAMS-matched)
BENCH = {"ECO2": {2020: 42.9, 2025: 42.9, 2050: 37.1, 2100: 15.9},
         "MIU": {2020: 0.05, 2030: 0.24, 2040: 0.31, 2050: 0.39, 2060: 0.46, 2100: 0.84},
         "SCC2025": 59.07}


def _style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_xlim(2020, 2100)


def _fit_y(ax, series, pad=0.06, floor=None):
    """Set y-limits from the data inside the 2020-2100 window only."""
    w = YEARS <= 2100
    lo = min(np.nanmin(np.asarray(x)[w]) for x in series)
    hi = max(np.nanmax(np.asarray(x)[w]) for x in series)
    span = hi - lo if hi > lo else 1.0
    lo = lo - pad * span if floor is None else floor
    ax.set_ylim(lo, hi + pad * span)


def idx(year):
    return int((year - 2020) / 5)


# ---------------------------------------------------------------------------

def validate() -> pd.DataFrame:
    one = run(world_one_region(), Scenario("DICE"))
    two = run(world_identical(2), Scenario("DICE_2ID"))
    rows = []
    for var, pts in (("ECO2", BENCH["ECO2"]), ("MIU", BENCH["MIU"])):
        for yr, ref in pts.items():
            a = one[var][idx(yr)] if var == "ECO2" else one[var][idx(yr), 0]
            b = two[var][idx(yr)] if var == "ECO2" else two[var][idx(yr)].mean()
            rows.append(dict(variable=var, year=yr, dice2023=ref, one_region=round(float(a), 3),
                             two_identical=round(float(b), 3)))
    rows.append(dict(variable="SCC", year=2025, dice2023=BENCH["SCC2025"],
                     one_region=round(float(one["SCC"][1, 0]), 2),
                     two_identical=round(float(two["SCC"][1].mean()), 2)))
    return pd.DataFrame(rows)


def run_main(temp_cap=None, fin=None, irc=None) -> dict:
    W = world_two_region()
    return {s.name.split("_T")[0]: run(W, s, fin=fin, irc=irc)
            for s in scenarios(fin=fin, irc=irc, temp_cap=temp_cap)}


def summary_table(res: dict) -> pd.DataFrame:
    base = res["REG"]["utility"]
    rows = []
    for k in SCEN_ORDER:
        r = res[k]
        pv_flows = lambda x: float(np.sum(x[:21] * 5 / (1.03 ** (YEARS[:21] - 2020))))
        rows.append({
            "scenario": k,
            "description": r["label"],
            "welfare_vs_REG_units": round(r["utility"] - base, 2),
            "EMDE_WACC_2030_pct": round(100 * r["WACC"][idx(2030)], 2),
            "EMDE_WACC_2050_pct": round(100 * r["WACC"][idx(2050)], 2),
            "EMDE_abatement_2050": round(float(r["MIU"][idx(2050), 1]), 3),
            "AE_abatement_2050": round(float(r["MIU"][idx(2050), 0]), 3),
            "EMDE_carbon_price_2050": round(float(r["CPRICE"][idx(2050), 1]), 1),
            "global_CO2_2050": round(float(r["ECO2"][idx(2050)]), 1),
            "warming_2100": round(float(r["TATM"][idx(2100)]), 2),
            "peak_warming": round(float(r["TATM"][:idx(2300)].max()), 2),
            "first_loss_share_2050": round(float(r["PHI"][idx(2050)]), 3),
            "IRC_input_index_2050": None if np.isnan(r["X"][0]) else round(float(r["X"][idx(2050)]), 3),
            "concessional_cost_2020_2120_PV3pct_trn": round(pv_flows(r["DONOR"]), 2),
            "institution_cost_2020_2120_PV3pct_trn": round(pv_flows(r["INST"]), 2),
        })
    return pd.DataFrame(rows)


def sensitivity() -> pd.DataFrame:
    base_f, base_i = FinanceParams(), IRCParams()
    cases = [("baseline", base_f, base_i)]
    for v in (0.03, 0.07):
        cases.append((f"spread0={v}", replace(base_f, spread0=v), base_i))
    for v in (1.5, 4.0):
        cases.append((f"kappa={v}", replace(base_f, kappa=v), base_i))
    for v in (0.3, 0.7):
        cases.append((f"halving_share={v}", base_f, replace(base_i, halving_share=v)))
    for v in (0.001, 0.0025, 0.01):
        cases.append((f"inst_cost_full={v}", base_f, replace(base_i, inst_cost_full=v)))
    for v in (0.05, 0.30):
        cases.append((f"delta={v}", base_f, replace(base_i, delta=v,
                      e0_norm=base_i.e0_norm)))
    W = world_two_region()
    rows = []
    for name, f, i in cases:
        sc = {s.name: s for s in scenarios(fin=f, irc=i)}
        out = {k: run(W, sc[k], fin=f, irc=i) for k in ("UNI", "REG", "FL", "JOINT")}
        b = out["REG"]["utility"]
        rows.append(dict(case=name,
                         gap_UNI_minus_REG=round(out["UNI"]["utility"] - b, 2),
                         gain_FL=round(out["FL"]["utility"] - b, 2),
                         gain_JOINT=round(out["JOINT"]["utility"] - b, 2),
                         JOINT_X_2050=round(float(out["JOINT"]["X"][idx(2050)]), 3),
                         JOINT_WACC_2050_pct=round(100 * out["JOINT"]["WACC"][idx(2050)], 2),
                         JOINT_warming_2100=round(float(out["JOINT"]["TATM"][idx(2100)]), 2)))
    return pd.DataFrame(rows)


def gross_irc_benefit() -> pd.DataFrame:
    """Welfare of the IRC paths with and without the institution-building cost."""
    W = world_two_region()
    rows = []
    reg = run(W, {s.name: s for s in scenarios()}["REG"])["utility"]
    for k in ("IRC_LOW", "IRC_HIGH"):
        sc = {s.name: s for s in scenarios()}[k]
        net = run(W, sc)["utility"] - reg
        free = run(W, sc, irc=replace(IRCParams(), inst_cost_full=0.0))["utility"] - reg
        rows.append(dict(scenario=k, gross_gain_units=round(free, 2), net_gain_units=round(net, 2),
                         implied_cost_units=round(free - net, 2)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures

def fig_wacc(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    yrs = YEARS
    for j, k in enumerate(SCEN_ORDER):
        axes[0].plot(yrs, 100 * res[k]["WACC"], color=COLORS[j], ls=STYLES[j], lw=2, label=k)
        axes[1].plot(yrs, res[k]["MIU"][:, 1], color=COLORS[j], ls=STYLES[j], lw=2, label=k)
    _style(axes[0], "EMDE clean-energy WACC", "percent")
    _style(axes[1], "EMDE emissions control rate", "share of baseline emissions")
    _fit_y(axes[1], [res[k]["MIU"][:, 1] for k in SCEN_ORDER], floor=0)
    axes[0].axhline(100 * FinanceParams().r_ae, color=INK2, lw=0.8, ls=":")
    axes[0].text(2098, 100 * FinanceParams().r_ae + 0.15, "AE WACC", ha="right", fontsize=8, color=INK2)
    axes[1].legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_climate(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for j, k in enumerate(SCEN_ORDER):
        axes[0].plot(YEARS, res[k]["ECO2"], color=COLORS[j], ls=STYLES[j], lw=2, label=k)
        axes[1].plot(YEARS, res[k]["TATM"], color=COLORS[j], ls=STYLES[j], lw=2, label=k)
    _style(axes[0], "Global CO2 emissions", "GtCO2 per year")
    _style(axes[1], "Atmospheric warming", "deg C above 1765")
    _fit_y(axes[0], [res[k]["ECO2"] for k in SCEN_ORDER], floor=0)
    _fit_y(axes[1], [res[k]["TATM"] for k in SCEN_ORDER])
    axes[1].legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_irc(res, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    irc = IRCParams()
    for k in ("IRC_LOW", "IRC_HIGH", "FL", "JOINT"):
        j = SCEN_ORDER.index(k)
        axes[0].plot(YEARS, res[k]["X"], color=COLORS[j], ls=STYLES[j], lw=2, label=k)
        axes[1].plot(YEARS, res[k]["E"] / irc.emax, color=COLORS[j], ls=STYLES[j], lw=2, label=k)
        if k in ("FL", "JOINT"):
            axes[2].plot(YEARS, res[k]["PHI"], color=COLORS[j], ls=STYLES[j], lw=2, label=k)
    _style(axes[0], "IRC input index X = I·P·B·T", "index (0 to 1)")
    _style(axes[1], "Institutional effectiveness E / Emax", "share of maximum")
    _style(axes[2], "First-loss share of clean capital", "share")
    _fit_y(axes[2], [res[k]["PHI"] for k in ("FL", "JOINT")], floor=0)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[2].legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_welfare(tab, path):
    names = {"UNI": "Uniform WACC (UNI)", "CONV": "Imposed convergence (CONV)",
             "JOINT": "First loss and institutions (JOINT)", "FL": "First loss only (FL)",
             "IRC_LOW": "Institutions, slow (IRC_LOW)", "IRC_HIGH": "Institutions, fast (IRC_HIGH)"}
    welfare = tab.set_index("scenario")["welfare_vs_REG_units"]
    fig, ax = plt.subplots(figsize=(7, 3.4), constrained_layout=True)
    for y, k in enumerate(names):
        v = welfare[k]
        ax.barh(y, v, height=0.6, color="#a6a6a6" if k in ("UNI", "CONV") else "#1f4e79")
        ax.text(v + (0.15 if v >= 0 else -0.15), y, f"{v:.1f}".replace("-", "\u2212"),
                va="center", ha="left" if v >= 0 else "right", fontsize=9, color=INK)
    ax.set_yticks(range(len(names)), names.values(), fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Welfare relative to REG (DICE-2023 utility units)", fontsize=9, color=INK)
    ax.set_xlim(min(welfare.min(), 0) - 1.2, welfare.max() + 1.2)
    ax.legend(handles=[Patch(color="#a6a6a6", label="Benchmark with no policy cost"),
                       Patch(color="#1f4e79", label="Policy scenario")],
              frameon=False, fontsize=8, loc="lower right")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK2, labelsize=8)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(out_dir="."):
    out = Path(out_dir)
    (out / "results").mkdir(exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    val = validate()
    val.to_csv(out / "results/validation_dice2023.csv", index=False)
    res = run_main()
    tab = summary_table(res)
    tab.to_csv(out / "results/scenarios_cost_benefit.csv", index=False)
    res2 = run_main(temp_cap=2.0)
    tab2 = summary_table(res2)
    tab2.to_csv(out / "results/scenarios_2C.csv", index=False)
    gross = gross_irc_benefit()
    gross.to_csv(out / "results/irc_gross_vs_net.csv", index=False)
    sens = sensitivity()
    sens.to_csv(out / "results/sensitivity.csv", index=False)
    paths = {}
    for k, r in res.items():
        paths[k] = {c: (r[c].tolist() if isinstance(r[c], np.ndarray) else r[c])
                    for c in ("years", "WACC", "SPREAD", "MIU", "ECO2", "TATM", "X", "E", "PHI",
                              "CPRICE", "DONOR", "INST")}
    (out / "results/paths_cost_benefit.json").write_text(json.dumps(paths))
    fig_wacc(res, out / "figures/fig1_wacc_abatement.png")
    fig_climate(res, out / "figures/fig2_emissions_warming.png")
    fig_irc(res, out / "figures/fig3_irc_first_loss.png")
    fig_welfare(tab, out / "figures/fig4_welfare.png")
    return dict(validation=val, main=tab, cap2c=tab2, gross=gross, sensitivity=sens)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
