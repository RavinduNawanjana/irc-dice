# IRC-DICE

**Institutions, first-loss finance and the cost of capital in a two-region DICE-2023 model**

Ravindu Nawanjana · Exploratory research code · Version 0.1.0 (December 2026)

---

## What this is

IRC-DICE extends DICE-2023 (Barrage and Nordhaus 2024) to two regions, advanced economies plus China (AE) and emerging and developing economies (EMDE), and makes the EMDE clean-energy cost of capital endogenous.

Two levers move it:

1. **Institutions.** The EMDE country spread falls as an institutional effectiveness stock accumulates. The stock follows the Institutional Reinforcement Cycle (IRC) from my MSc research:

   E(t+1) = (1 − δ) E(t) + γ (I · P · B · T)^θ

   where I is institutional collaboration, P policy and regulatory alignment, B blended finance effectiveness and T transparency and accountability.
2. **Capital structure.** A first-loss concessional tranche absorbs expected losses that private senior lenders would otherwise price with a markup.

The planner chooses emissions control, savings, the first-loss share and the pace of institution-building together, subject to climate damages.

The model is exploratory. The DICE-2023 core matches published results to rounding, except the 2020 social cost of carbon (see Validation). The finance and IRC blocks use an illustrative calibration, documented below, that is meant to show mechanisms and orders of magnitude rather than to support quantitative policy claims.

## Why it matters

Integrated assessment models now differentiate the cost of capital by region and technology:

- GCAM (Iyer et al. 2015, *Nature Climate Change*), where national institutions affect financing costs in electricity generation;
- TIAM-UCL (Ameli et al. 2021, *Nature Communications*);
- five models compared in Calcaterra et al. (2024, *Nature Energy*);
- REMIND's WACC module;
- GCAM (Frilingou et al. 2026, *Nature Communications*) and IMAGE (Waidelich et al. 2026, *Nature Climate Change*).

In these models the **country** risk premium is set outside the model. It is held fixed, converges along an imposed path, or follows projected income. Yu et al. (2026) study optimal carbon prices under unequal clean energy financing costs. Calcaterra et al. note that country risk depends on the quality of institutions but remain agnostic about which policies would deliver convergence.

The endogenous channels that exist are learning from deployment (financing experience curves, Egli et al. 2018; Campiglio et al. 2024, in a one-region growth model without damages) and development-finance risk-sharing in IMACLIM-R (Briera and Lefèvre 2024).

To my knowledge, no welfare-maximizing IAM with climate damages has the country premium falling with an accumulating institutional stock and an explicit first-loss tranche, with carbon pricing, institution-building and concessional capital chosen jointly. That is the gap this code explores. My search ran to December 2026 and may have missed work.

The claim is limited to that combination. Regional WACCs, endogenous financing costs and blended finance have each been modeled before.

## Model

### Core

The core is DICE-2023, reimplemented in Pyomo and solved with IPOPT. It has 81 five-year periods from 2020, the DFAIR carbon cycle, a two-box temperature model, quadratic damages and DICE-2023 preferences, including the risk-adjusted discount rate and the precautionary term. With one region it matches the published DICE-2023 optimal results to rounding, except the 2020 social cost of carbon.

### Regions

The two regions aggregate a 12-region calibration that DICEModel.jl calls RICE2023. It is an unofficial RICE-style calibration, not a release by the RICE authors. Its 2020 population is 7,345 million, against 7,753 million in DICE-2023, so the two-region model differs from DICE-2023 even with equal financing costs (UNI warms by 2.36 °C in 2100, against 2.58 °C in DICE-2023).

The regions are:

| Region | Members |
|---|---|
| AE | USA, EU, Japan, other high income, China |
| EMDE | Russia, Eastern Europe, India, Middle East, Sub-Saharan Africa, Latin America, rest of world |

China is grouped with AE because the IEA reports EMDE cost-of-capital figures excluding China.

The regions differ in:

- population;
- capital and output;
- emissions intensity;
- land-use emissions;
- damage coefficients.

TFP growth is common to both regions. There is no trade or general transfer between them. The welfare function is utilitarian over people, with equal regional weights.

### Cost of capital

The DICE abatement cost is treated as financed at the AE clean-energy WACC r_AE. For EMDE:

| Quantity | Equation |
|---|---|
| Country spread | s(t) = s₀ · exp(−λ (E(t) − E₀)) |
| Expected lifetime loss | m(t) = s(t) · D / κ |
| Senior spread with first loss φ | s(t) · exp(−φ / m(t)) |
| Blended WACC | w(t) = r_AE + s(t) · exp(−φ / m(t)) |
| Abatement-cost multiplier | 1 + s_K · (CRF(w, n) / CRF(r_AE, n) − 1) |
| Expected losses borne by the concessional funder | K_clean · (s / κ) · (1 − exp(−φ / m)) |
| Clean capital | K_clean = s_K · ABATE / CRF(w, n) |
| Institution-building cost | c · ((X − X₀) / (1 − X₀))² · Y_EMDE, where X = I·P·B·T |

Notes on the cost-of-capital block:

- **First-loss tranche.** Lifetime losses are assumed exponentially distributed, so a first-loss tranche of thickness φ cuts senior expected loss by exp(−φ/m). Private lenders price expected loss with a markup κ > 1; a diversified concessional funder bears it at cost.
- **Risk transfer, not removal.** First loss moves risk to the funder. It raises welfare by removing the private markup (κ above 1) and by moving losses to AE, where consumption has a lower marginal utility. Institutions lower the risk itself. This follows the policy versus financial de-risking distinction in UNDP's DREI framework (Waissbein et al. 2013).
- **Rating cap.** First loss can remove at most half of the senior spread, which corresponds to the limited rating uplift from partial guarantees.
- **Who pays.** Institution-building costs and first-loss losses are paid out of AE consumption.
- **IRC inputs.** The inputs X(t) are either fixed, follow a path, or are chosen by the planner, with a cap on how fast X can rise.

## Calibration

| Parameter | Value | Source and status |
|---|---|---|
| DICE-2023 core | GAMS defaults | Barrage and Nordhaus (2024, PNAS); DICE2023-b-4-3-10.gms, as transcribed in DICEModel.jl (MIT) |
| Regional data | RICE2023 12-region (unofficial) | DICEModel.jl `RICE2023()` (MIT), aggregated to two regions |
| AE clean-energy WACC r_AE | 5% | IEA WEO 2024 assumption of 4–7% for solar PV and onshore wind; IRENA (2023) 4.0–5.4% for Western Europe and North America |
| EMDE spread s₀ | 5 points (EMDE WACC 10%) | IEA (2024) *Reducing the Cost of Capital*: EMDE solar cost of capital "well over twice" AE. Sensitivity at 3 and 7 points |
| Asset life n | 25 years | Standard for utility-scale renewables |
| Capital share of abatement cost s_K | 0.70 | Set to match IEA financing shares of LCOE (about 25–30% in AE, about 50% in EMDE). LCOE then rises by about 72% when WACC goes from 2% to 10%, against about 80% in IRENA (2023) |
| Private markup over expected loss κ | 2.5 | Illustrative. Sensitivity at 1.5 and 4 |
| Effective duration D | 10 years | Illustrative |
| First-loss rating cap | at most 50% of senior spread | Illustrative, guided by the roughly three-notch cap on rating uplift from partial guarantees (IMF WP/2025/002) |
| IRC δ, γ, θ | 0.15 per year, 0.5, 0.5 | IRC paper (Nawanjana 2026), conceptual values, not estimated. γ does not affect the results, because effectiveness is measured relative to its maximum, γ/δ |
| Starting effectiveness E₀/E_max | 0.643 | Mean of the survey's current-architecture construct (CFA1–CFA4, n = 103), rescaled from the 1–5 scale to 0–1 |
| Starting inputs I, P, B, T | 0.850, 0.766, 0.765, 0.828 | Survey construct profile, scaled so that I·P·B·T = (E₀/E_max)², placing the system at its 2020 steady state |
| λ | 0.58 per unit of E | Set so that full institutional effectiveness halves the 2020 spread. The IEA attributes 70–80% of the gap to country factors; IMF WP/2025/73 finds a one-unit WGI improvement lowers EM sovereign spreads by about 22–29% |
| Institution-building cost c | 0.5% of EMDE output at X = 1 | Illustrative. Sensitivity from 0.1% to 1% |

The survey measures practitioners' perceptions. It does not estimate δ, γ or θ, and the starting values are a transparent anchor, not a measurement of institutional quality.

## Validation

Cost-benefit optimal run, one region and two identical regions, against DICE-2023:

| Variable | Year | DICE-2023 | One region | Two identical regions |
|---|---|---|---|---|
| CO₂ emissions (GtCO₂) | 2020 | 42.9 | 42.94 | 42.94 |
| | 2050 | 37.1 | 37.06 | 37.06 |
| | 2100 | 15.9 | 15.89 | 15.89 |
| Emissions control rate | 2030 | 0.24 | 0.240 | 0.240 |
| | 2050 | 0.39 | 0.392 | 0.392 |
| | 2100 | 0.84 | 0.840 | 0.840 |
| Temperature (°C above 1765) | 2050 | 1.92 | 1.92 | 1.92 |
| | 2100 | 2.58 | 2.58 | 2.58 |
| Social cost of carbon (2019 USD/tCO₂) | 2025 | 59.07 | 59.07 | 59.07 |

The 2020 social cost of carbon does not match. The model gives USD 9.22, against USD 50 in the published paper, because 2020 emissions do not enter the carbon reservoirs in this code. That value should not be used.

Benchmarks come from the GAMS-matched test suite and documentation of DICEModel.jl, and the 2025 SCC from PyDICE-2023 and Barrage and Nordhaus (2024). The tests in `tests/` check emissions, the control rate and the 2025 social cost of carbon automatically.

## Scenarios

| Name | EMDE cost of capital |
|---|---|
| UNI | Same as AE (the standard DICE assumption) |
| REG | Spread fixed at its 2020 level |
| CONV | Spread converges linearly to zero by 2050 (imposed, as in Calcaterra et al. 2024) |
| IRC_LOW | IRC inputs close a quarter of their gap by 2050 |
| IRC_HIGH | IRC inputs reach 0.95 by 2050 |
| FL | Planner chooses the first-loss share; institutions unchanged |
| JOINT | Planner chooses carbon pricing, institution-building and first loss together |

## Results (cost-benefit optimal, illustrative calibration)

Welfare is measured relative to REG in DICE-2023 utility units. With two regions these units are not dollars. Under equal weights, a 2020 dollar of consumption adds about 0.41 units in AE and 1.23 units in EMDE.

| Scenario | Welfare vs REG | EMDE WACC 2050 | EMDE abatement 2050 | Warming 2100 (°C) |
|---|---|---|---|---|
| UNI | +11.3 | 5.0% | 0.339 | 2.36 |
| REG | 0.0 | 10.0% | 0.285 | 2.43 |
| CONV | +11.0 | 5.0% | 0.340 | 2.36 |
| IRC_LOW | +1.5 | 9.3% | 0.291 | 2.42 |
| IRC_HIGH | −0.9 | 8.1% | 0.303 | 2.40 |
| FL | +4.5 | 7.5% | 0.305 | 2.40 |
| JOINT | +5.4 | 7.3% | 0.307 | 2.40 |

Full tables are in `results/`, and figures are in `figures/`.

**What the results show, under these assumptions**

1. **A regional cost of capital is costly.** Holding the EMDE WACC at twice the AE level reduces EMDE abatement and welfare relative to a uniform WACC. This matches the direction of Ameli et al. (2021) and Calcaterra et al. (2024).
2. **Imposed convergence recovers almost the whole gap,** because the convergence is assumed rather than produced.
3. **Endogenous institutions are slower and costly.** When the spread falls only as the IRC stock accumulates, and institution-building has a cost, the net financing-channel gain is much smaller.
   - Fast institutional change (IRC_HIGH) has a gross financing benefit of about 5.1 but costs about 6.0 in this calibration (`results/irc_gross_vs_net.csv`).
   - Better institutions have benefits well beyond clean-energy finance, so this comparison covers only the financing channel.
   - The comparison suggests imposed-convergence scenarios may overstate what is achievable unless institutional reform is cheap.
4. **First loss raises welfare for two reasons.** It removes the private markup over expected loss, and it moves the cost of losses to AE, whose consumption has a lower marginal utility under equal weights. With no markup (κ = 1) the gain is 2.6, against 4.5 at baseline. With no markup and EMDE paying the losses, it is zero. In this calibration the first-loss share sits at the rating-uplift cap, so that cap, not the optimizer, determines its size.
5. **The joint policy does best among the feasible policies.** It pairs first loss with gradual institution-building and closes roughly half of the UNI–REG gap.
6. **Gains are larger under a 2 °C ceiling.** The UNI–REG gap rises to about 18 and JOINT recovers about 9 (`results/scenarios_2C.csv`).

The ranking UNI, JOINT, FL, REG holds in every case in `results/sensitivity.csv`. The sign of IRC_HIGH does not. In separate reruns it turns positive with an initial spread of 7 points (+0.92), with an institution-building cost of 0.25% (+2.07) or 0.1% (+3.87) of output, and when full effectiveness removes 70% of the spread (+1.25).

## Limitations

- **IRC parameters are not estimated.** δ, γ, θ, λ, κ and the institution-building cost are illustrative. Estimating them needs panel data on institutional inputs and realized financing costs.
- **First-loss pricing is simple.** Losses are assumed exponentially distributed and the rating cap is crude. A structural credit model (for example Vasicek) would be more defensible.
- **Two regions hide large differences.** The EMDE aggregate masks wide variation in cost of capital, from India to Sub-Saharan Africa.
- **No trade and no general transfers, with utilitarian equal weights.** Regional results depend on the welfare weights (Negishi weights versus equal weights).
- **The cost of capital affects only abatement costs.** It does not affect the general capital stock or the AE cost of capital, and there is no deployment-driven learning in financing costs.
- **Nominal versus real rates.** WACC figures are treated as real. Some sources report nominal, after-tax rates.

## Reproduce

```bash
pip install -r requirements.txt
idaes get-extensions            # installs the IPOPT solver; or: conda install -c conda-forge ipopt
pip install -e .
pytest -q                       # validation against DICE-2023
python -m irc_dice.analysis .   # all results and figures, about three minutes
```

Or open `notebooks/irc_dice.ipynb`, which reproduces every table and figure.

## Repository

```
irc_dice/params.py      DICE-2023, RICE2023 aggregation, finance and IRC parameters
irc_dice/model.py       Pyomo model, solver, results
irc_dice/scenarios.py   scenario definitions
irc_dice/analysis.py    experiments, tables, figures
tests/test_model.py     validation tests
notebooks/irc_dice.ipynb
results/                CSV and JSON outputs
figures/                PNG figures
site/irc-dice.qmd       project page for the website
```

## References

- Ameli, N., Dessens, O., Winning, M., et al. (2021). Higher cost of finance exacerbates a climate investment trap in developing economies. *Nature Communications* 12, 4046. https://doi.org/10.1038/s41467-021-24305-3
- Barrage, L. and Nordhaus, W. (2024). Policies, projections, and the social cost of carbon: Results from the DICE-2023 model. *PNAS* 121(13), e2312030121. https://doi.org/10.1073/pnas.2312030121
- Briera, T. and Lefèvre, J. (2024). Reducing the cost of capital through international climate finance to accelerate the renewable energy transition in developing countries. *Energy Policy* 188, 114104. https://doi.org/10.1016/j.enpol.2024.114104
- Calcaterra, M., Aleluia Reis, L., Fragkos, P., et al. (2024). Reducing the cost of capital to finance the energy transition in developing countries. *Nature Energy* 9(10), 1241–1251. https://doi.org/10.1038/s41560-024-01606-7
- Campiglio, E., Spiganti, A. and Wiskich, A. (2024). Clean innovation, heterogeneous financing costs, and the optimal climate policy mix. *Journal of Environmental Economics and Management* 128, 103071. https://doi.org/10.1016/j.jeem.2024.103071
- Egli, F., Steffen, B. and Schmidt, T. S. (2018). A dynamic analysis of financing conditions for renewable energy technologies. *Nature Energy* 3, 1084–1092.
- Frilingou, N., Van de Ven, D.-J., Sampedro, J., et al. (2026). Regional impacts on decarbonisation under evolving financing conditions for energy technologies. *Nature Communications* 17, 6611. https://doi.org/10.1038/s41467-026-73522-1
- IEA (2024). *Reducing the Cost of Capital: Strategies to Unlock Clean Energy Investment in Emerging and Developing Economies*. Paris: IEA.
- IRENA (2023). *The Cost of Financing for Renewable Power*. Abu Dhabi: IRENA.
- Iyer, G. C., Clarke, L. E., Edmonds, J. A., et al. (2015). Improved representation of investment decisions in assessments of CO₂ mitigation. *Nature Climate Change* 5, 436–440. https://doi.org/10.1038/nclimate2553
- Kotchen, M. J. and Vogt, A. (2025). Is the emphasis on cofinancing good for environmental multilateral funds? *World Development* 187, 106831. https://doi.org/10.1016/j.worlddev.2024.106831
- Lonergan, K. E., Egli, F., Osorio, S., et al. (2023). Improving the representation of cost of capital in energy system models. *Joule* 7(3), 469–483. https://doi.org/10.1016/j.joule.2023.02.004
- Nawanjana, R. (2026). The role of multilateral climate funds in shaping the architecture of climate finance. Proceedings of ICBS 2026 and ICOBI 2026; SSRN preprint.
- Waidelich, P., Crassier, C., de Boer, H. S., et al. (2026). The impact of financing cost differences on global energy and industry decarbonization. *Nature Climate Change* 16, 1178–1186. https://doi.org/10.1038/s41558-026-02756-0
- Waissbein, O., Glemarec, Y., Bayraktar, H. and Schmidt, T. S. (2013). *Derisking Renewable Energy Investment*. New York: UNDP.
- Yu, X., Fan, Y. and Xiao, B. (2026). Global carbon pricing under financing inequality. *Energy Economics* 157, 109273. https://doi.org/10.1016/j.eneco.2026.109273

## Acknowledgments and copyright

The DICE-2023 equations and parameters follow the published model and its GAMS code (Barrage and Nordhaus 2024). Parameter values and the RICE2023 regional calibration were taken from DICEModel.jl (A. Lobianco, MIT License). Validation benchmarks come from the DICEModel.jl test suite and PyDICE-2023 (MIT License). This repository is an independent Python reimplementation and does not include code from those projects or from the official GAMS distribution.

Copyright (c) 2026 Ravindu Nawanjana. All rights reserved. See `LICENSE` for terms.
