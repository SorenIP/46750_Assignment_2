# Question 2 - Pricing problem DP (Group 12, 46750 Assignment 2)

Uses the model of `../Question 1` (data loader, `CommunityModel`). Nothing in Question 1 is changed.

## Contents
| File | What it is |
|---|---|
| `report/Q2_formulation.tex` | On paper: member best response, KKT, manager's problem as MILP (KKT + strong duality + big-M), DP = C claim |
| `report/Q2_preview.tex/.pdf` | Compile from this folder: `pdflatex report/Q2_preview.tex` (twice) |
| `code/check_q2_formulas.py` | Numerical check of the formulas on the base case (needs `../Question 1`) |

Run the check: `python code/check_q2_formulas.py` -> KKT residual ~4e-16, dual objective gap ~1e-14, best response = cost in C to ~2e-14.

## Plan
1. Best response + KKT (done)  2. MILP reformulation (done)  3. Implement DP, check it equals C, compare prices with C duals, indifferent member-hours  4. Variants: budget balance, individual rationality, infeasibility fix  5. Metrics and hypotheses  6. Sensitivity study  7. Indifference discussion  8. Q2 section and recommendation

## Change log
- 2026-11-04: folder created; formulation and check added.
- 2026-11-08: formulation rewritten in the Assignment 1 notation (group 16 report); added relation to the price ladder of Assignment 1.

## Question 3 stochastic pricing variants

The scenario generator saves the fixed in-sample and out-of-sample sets used by the Q3 models:

```bash
python -m src.q3_scenarios
```

Run the risk-neutral expected-cost baseline, then the CVaR, chance-requirement, and all-scenario variants:

```bash
python -m src.q3_sdp --set IS_N5 --no-oos
python -m src.q3_sdp --set IS_N5 --objective CVaR --gamma 0.5 --cvar-alpha 0.95
python -m src.q3_sdp --set IS_N10 --requirements chance --epsilon 0.1
python -m src.q3_sdp --set IS_N5 --requirements every_scenario --cap-mode every_scenario
```

Omit `--no-oos` to evaluate each optimized price on the fixed `OOS_N100` set. Results are saved under
`results/base/Q3_SDP/`. The `expected` set is the one-scenario validation case. The Q3 model does not use a
Q2 price warm start.

`--requirements every_scenario` means no budget deficit and hard IR for every member in every scenario; it does
not require exact zero budget balance in every scenario. Requirement chance constraints use one scenario indicator
jointly for no-deficit and all members' IR. Cap chance constraints use a separate indicator jointly over all hours.
Thus, if both chance options are enabled, each has its own `epsilon` bound.

Compare unregularized and regularized prices by running the same configuration twice:

```bash
python -m src.q3_sdp --set IS_N5 --time 300
python -m src.q3_sdp --set IS_N5 --time 300 --regularize-prices
```

The regularized run first optimizes the original SDP objective, then minimizes the sum of absolute price
deviations from the saved uniform C-dual prices in `results/base/DP_base/DP_base_prices.csv` (`posted_price`).
The original objective may increase by at most `--regularization-tolerance` times its stage-one absolute value
(default 0.1%). If those C-dual prices are missing, generate them with `python main.py --DP-base`. The `--time`
budget is shared across both optimization stages; if stage one consumes it all, the saved solution remains
unregularized and the summary marks that fact. No Q2 `DP^ind` prices are used as a warm start or reference.
If the base community or contract inputs have changed since the C-dual file was generated, rerun `python main.py --DP-base`
before the regularized solve.
Use `--no-oos` on both commands for a quicker in-sample-only comparison; omit it on both to compare on the same
out-of-sample scenarios.

Visualize every saved SDP run with scenario-level cost, budget, cap-exceedance and IR-shortfall comparisons,
plus each price vector's distance from the C-dual reference:

```bash
python -m src.q3_plot_sdp
```

The plotter writes one in-sample figure per training scenario set and an out-of-sample figure for each available
training/OOS pair under `results/base/Q3_SDP/`. Runs without an OOS results file still appear in the in-sample figures.
