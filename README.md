# 46750 Assignment 2 – Group 12: Capacity contracts, dynamic pricing and uncertain members

Code, data and results for the report. Every table and figure can be reproduced with the commands below.
All commands run from the repository root.
Note that this readME was generated with AI (Claude Code, Opus 5.5, Anthropic)

## Repository structure

| Path | Content |
|---|---|
| `main.py` | Entry point: Questions 1–2 and the Question 3 scenarios/baseline (flags below) |
| `src/` | Models: data loader, member LP, community models R/I/C, DP variants (Q2), Q3 scenarios, evaluator, SDP, sweeps, figures |
| `data/` | Input data (community, appliances, contract, weekly profiles, Q3 uncertainty hyper-parameters) |
| `results/base/` | All outputs used in the report (CSV + figures), one sub-folder per experiment |
| `run_dp_queue.py`, `run_q2_final.py` | Long Q2 runs (MILP queue with time limits; `.bat` files start them on Windows) |
| `code/` | Q2 formula check and Q2 sensitivity figure |

**Question 3 scenarios** (generated, all in `results/base/Q3_scenarios/`):

| Set | N | Seed | Use |
|---|---|---|---|
| `IS_N2`, `IS_N3`, `IS_N5`, `IS_N10` | 2, 3, 5, 10 | 1 | In-sample, nested (first *n* scenarios of the same draw) |
| `IS_N10_cv` | 10 | 2 | Second in-sample draw (stability check) |
| `OOS_N100` | 100 | 1000 | Out-of-sample test set, the same for every model (common random numbers) |
| `IS_N5_s0p5`, `OOS_N100_s0p5` | 5, 100 | 1, 1000 | E5: θ ∈ [0.9, 1.1], built as θ_s = 1 + s(θ − 1) from the base draws |
| `IS_N5_s2`, `OOS_N100_s2` | 5, 100 | 1, 1000 | E5: θ ∈ [0.6, 1.4] |

For each set: `<set>.json` (scenarios), `<set>_theta.csv` (θ per member) and `<set>_R_costs.csv` / `<set>_I_costs.csv`
(each member's cost without contract / with an individual contract in each scenario, used for
C_ref = min(C_R, C_I); `_alphaX` versions are for other penalty levels). `seeds.json` lists the seeds, and the
large-sample check (seed 12345) compares the sample mean and variance with the distribution.
`scenario_checks.csv` / `scenario_checks_spread.csv` hold the validation (bounds, mean, daily minimum,
indices, probabilities, reproducibility, nesting).

## Reproducing the report

The MILPs in Questions 2–3 have many optimal price vectors:
a rerun reproduces the costs, but the out-of-sample budget/IR split can differ with another Gurobi version or
thread count. The CSV files in `results/` are the ones the report is based on.

### Question 1 – Contracts R, I, C

| Report | Command | Output | Time |
|---|---|---|---|
| Model R (no contract) | `python main.py --R` | `results/base/R/` | s |
| Model I (individual contracts) | `python main.py --I` | `results/base/I/` | s |
| Model C (community contract), settlement | `python main.py --C` | `results/base/C/` | s |
| Fig. 5, sensitivity (β, cap, α) | `python main.py --sweep` | `results/base/sweep/` | ~1 min |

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

### E5: uncertainty level (spread of theta)

The recommendation is conditional on how predictable the members are. `src/q3_spread.py` scales the theta bounds
around 1 by s = 0.5 ([0.9, 1.1]) and s = 2 ([0.6, 1.4]); s = 1 is the base study ([0.8, 1.2]). Sets are built from
the base draws as theta_s = 1 + s (theta - 1) (common random numbers). Every model is tested on the OOS set of its
own spread. The deterministic baseline is only re-evaluated (its prices do not depend on s).

```bash
python -m src.q3_spread --sets          # IS_N5_s0p5, OOS_N100_s0p5, IS_N5_s2, OOS_N100_s2 (+ checks)
python -m src.q3_spread --dry-run       # list runs
python -m src.q3_spread                 # SDP^E and SDP^CC eps=0 at s = 0.5, 2 (<= 4 x 30 min)
python -m src.q3_spread --with-every    # also every-scenario requirements (<= 2 x 30 min more)
python -m src.q3_spread --table         # results/base/Q3_SDP/sweep/q3_spread_study.csv
```
