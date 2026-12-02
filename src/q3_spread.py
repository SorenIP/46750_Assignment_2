"""Question 3, E5: uncertainty level. Does modelling the uncertainty pay off more when members are less predictable?

The spread of theta (profile exponent) is scaled around its mean 1: bounds [1 - 0.2 s, 1 + 0.2 s] for
s in {0.5, 1, 2}, i.e. [0.9, 1.1], [0.8, 1.2] (the base study) and [0.6, 1.4]. Mean and Beta concentration
(kappa = 2, uniform) are unchanged. The sets are built from the base draws of the same seed as
theta_s = 1 + s (theta_1 - 1), which is exactly Uniform(1 - 0.2 s, 1 + 0.2 s): every spread level uses common random
numbers, in sample and out of sample. (Redrawing with scaled bounds does NOT give this: numpy's beta() switches
algorithm when a, b are not exactly 1, e.g. a = 1.0000000000000002.)

Models at N = 5 (IS_N5_s<s>), each tested on the out-of-sample set OF ITS OWN spread (OOS_N100_s<s>):
  baseline   deterministic DP (theta = 1): its prices do not depend on s, so they are only re-evaluated
  neutral    SDP^E (risk-neutral, expected requirements)
  eps0       SDP^CC with epsilon = 0 (no deficit + IR in every in-sample scenario, jointly)
  every      requirements every_scenario (optional; same constraint set as eps0, written without indicators)
s = 1 reuses the existing runs on IS_N5 / OOS_N100, so nothing is re-solved for it.

    python -m src.q3_spread --sets             # 1) draw + check + save the scenario sets (seconds)
    python -m src.q3_spread --dry-run          # 2) list runs and which are done
    python -m src.q3_spread                    # 3) solve neutral + eps0 at s = 0.5, 2 (<= 4 x 30 min), then table
    python -m src.q3_spread --with-every       #    also the every-scenario model (<= 2 x 30 min more)
    python -m src.q3_spread --table            # 4) only rebuild the comparison table from saved results
"""
from __future__ import annotations

import argparse
import copy
import json

import pandas as pd

from src.data_loader import load_community
from src.q3_evaluate import evaluate_prices, load_scenarios, summarize
from src.q3_scenarios import OUT as SCEN_DIR, SEEDS, check, load, save
from src.scenario_generation import QUANTITIES, draw_scaling_scenarios, merge_scenarios, rules_to_spec, set_rule
from src.q3_sdp import OUT, SOL_DIR, _number_tag, run_name, run_sdp

SPREADS = (0.5, 2.0)                     # s = 1 is the base study
HALF_WIDTH = 0.2                         # base bounds 0.8 .. 1.2
N_IS, TIME = 5, 1800.0
STUDY = OUT / "sweep" / "q3_spread_study.csv"
BASELINE = "SDP_neutral_expected"        # deterministic DP prices (theta = 1)

MODELS = {   # key -> (label, run_sdp kwargs, warm-start candidates at the same spread / at s = 1)
    "neutral": ("SDP^E", {}, []),
    "eps0": ("SDP^CC eps=0", {"requirements": "chance", "epsilon": 0.0}, []),
    "every": ("SDP every-scenario", {"requirements": "every_scenario"}, ["eps0"]),
}


def tag(s: float) -> str:
    return "" if s == 1.0 else f"_s{_number_tag(s)}"


def set_names(s: float) -> tuple[str, str]:
    return f"IS_N{N_IS}{tag(s)}", f"OOS_N100{tag(s)}"


def scaled_scenarios(app: dict, com: dict, rules: dict, n: int, seed: int, s: float) -> list[dict]:
    """The base study's draws (same seed, same streams) with every profile theta mapped to 1 + s (theta - 1)."""
    spec = rules_to_spec(rules, [m["consumer_id"] for m in com["consumers"]])
    for q in QUANTITIES:
        set_rule(spec, q, None, n_scenarios=n if q == "profile" else 1)
    scaling = draw_scaling_scenarios(spec, seed)
    scaling["profile"] = {c: 1.0 + s * (v - 1.0) for c, v in scaling["profile"].items()}
    return merge_scenarios(app, com, scaling, mode="aligned", n_merged=n, seed=seed)


def make_sets() -> pd.DataFrame:
    """Draw IS_N5_s<s> and OOS_N100_s<s> with the seeds of IS_N5 / OOS_N100 and scaled bounds; check and save."""
    app, com, rules = load("d1")
    ids = [m["consumer_id"] for m in com["consumers"]]
    rows = {}
    for s in SPREADS:
        r = copy.deepcopy(rules)
        p = r["quantities"]["profile"]
        p["lo"], p["hi"] = 1.0 - HALF_WIDTH * s, 1.0 + HALF_WIDTH * s
        for name, n, seed in ((set_names(s)[0], N_IS, SEEDS["in_sample"]),
                              (set_names(s)[1], 100, SEEDS["out_of_sample"])):
            scen = scaled_scenarios(app, com, rules, n, seed, s)
            chk = check(app, com, r, scen, n, seed)          # index_err / reproducible refer to a redraw: dropped
            rows[name] = {"spread": s, "lo": p["lo"], "hi": p["hi"],
                          **{k: v for k, v in chk.items() if k not in ("index_err", "reproducible")}}
            # common random numbers: theta_s - 1 = s (theta_1 - 1)
            base = json.loads((SCEN_DIR / f"{name.replace(tag(s), '')}.json").read_text())["scenarios"]
            rows[name]["crn_err"] = max(abs((a["theta"]["profile"][c] - 1) - s * (b["theta"]["profile"][c] - 1))
                                        for a, b in zip(scen, base) for c in ids)
            save(name, scen, seed, n, ids)
    df = pd.DataFrame(rows).T
    df.to_csv(SCEN_DIR / "scenario_checks_spread.csv")
    print(df[["spread", "lo", "hi", "theta_min", "theta_max", "bounds_ok", "mean_sample", "crn_err",
              "daily_min_err_kWh", "profile_err", "prob_sum"]].to_string())
    return df


def runs(with_every: bool) -> list[dict]:
    out = []
    keys = ["neutral", "eps0"] + (["every"] if with_every else [])
    for k in keys:                       # model by model, so an interrupted sweep still gives complete pairs
        label, kw, warm_same = MODELS[k]
        for s in SPREADS:
            is_set, oos_set = set_names(s)
            warm = [run_name(is_set, **MODELS[w][1]) for w in warm_same] + [run_name(f"IS_N{N_IS}", **kw)]
            out.append({"key": k, "label": label, "spread": s, "set": is_set, "oos": oos_set, "kw": kw,
                        "name": run_name(is_set, **kw), "warm": warm})
    return out


def _done(name: str, oos: str) -> bool:
    return (OUT / f"{name}_prices.csv").exists() and (OUT / f"{name}_on_{oos}.csv").exists()


def solve(with_every: bool, dry: bool, force: bool) -> None:
    todo = runs(with_every)
    for r in todo:
        state = "done" if _done(r["name"], r["oos"]) and not force else f"to run (limit {TIME / 60:.0f} min)"
        print(f"  s={r['spread']:<4} {r['label']:<20} {r['name']:<50} {state}")
    if dry:
        return
    for r in todo:
        if _done(r["name"], r["oos"]) and not force:
            continue
        ws = next((w for w in r["warm"] if (SOL_DIR / f"{w}.sol").exists()), None)
        print(f"\n=== E5 {r['label']} s={r['spread']}: {r['name']} (warm start {ws}) ===", flush=True)
        run_sdp(r["set"], TIME, oos_set=r["oos"], warm_start=ws, **r["kw"])


def _oos(model: str, oos: str) -> dict:
    f = OUT / f"{model}_on_{oos}.csv"
    return summarize(pd.read_csv(f, index_col="scenario")) if f.exists() else {}


def baseline_oos(s: float) -> dict:
    """Deterministic prices on the OOS set of spread s (evaluated once, then read from file)."""
    oos = set_names(s)[1]
    f = OUT / f"{BASELINE}_on_{oos}.csv"
    if not f.exists():
        prices = pd.read_csv(OUT / f"{BASELINE}_prices.csv", index_col="hour")
        com = load_community("base", day="d1")
        df, mem = evaluate_prices(com, {c: prices[c].to_numpy() for c in prices}, load_scenarios(oos), oos)
        df.to_csv(f)
        mem.to_csv(OUT / f"{BASELINE}_on_{oos}_members.csv", index=False)
    return _oos(BASELINE, oos)


def table(with_every: bool = True) -> pd.DataFrame:
    summary = pd.read_csv(OUT / "SDP_summary.csv").set_index("model")
    rows = []
    for s in sorted((1.0, *SPREADS)):
        is_set, oos = set_names(s)
        base = baseline_oos(s)
        entries = [("baseline", "DP (theta = 1)", BASELINE, base)]
        for k in ("neutral", "eps0", "every"):
            name = run_name(is_set, **MODELS[k][1])
            entries.append((k, MODELS[k][0], name, _oos(name, oos)))
        for k, label, name, m in entries:
            if not m:
                continue
            rows.append({"spread": s, "theta_lo": 1 - HALF_WIDTH * s, "theta_hi": 1 + HALF_WIDTH * s,
                         "model_key": k, "label": label, "model": name, "oos_set": oos,
                         "mip_gap": summary["stage1_mip_gap"].get(name) if k != "baseline" else 0.0,
                         "cost_mean_DKK": m["cost_mean_DKK"], "cost_CVaR95_DKK": m["cost_CVaR95_DKK"],
                         "P_cap_exceeded": m["P_cap_exceeded"], "P_budget_deficit": m["P_budget_deficit"],
                         "P_any_IR_violation": m["P_any_IR_violation"],
                         "P_requirement_violation": m["P_requirement_violation"],
                         "budget_deficit_mean_DKK": m["budget_deficit_mean_DKK"],
                         "IR_shortfall_total_mean_DKK": m["IR_shortfall_total_mean_DKK"],
                         # value of modelling the uncertainty: what the model saves / avoids against the baseline
                         "VSS_cost_DKK": base["cost_mean_DKK"] - m["cost_mean_DKK"],
                         "dP_requirement_violation": base["P_requirement_violation"] - m["P_requirement_violation"]})
    df = pd.DataFrame(rows)
    STUDY.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(STUDY, index=False)
    print(df[["spread", "label", "cost_mean_DKK", "cost_CVaR95_DKK", "P_requirement_violation",
              "IR_shortfall_total_mean_DKK", "VSS_cost_DKK", "dP_requirement_violation", "mip_gap"]]
          .round(4).to_string(index=False))
    print(f"-> {STUDY}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", action="store_true", help="draw and save the scenario sets, then stop")
    ap.add_argument("--dry-run", action="store_true", help="list the runs without solving")
    ap.add_argument("--table", action="store_true", help="only build the comparison table")
    ap.add_argument("--with-every", action="store_true", help="also solve the every-scenario model")
    ap.add_argument("--force", action="store_true", help="re-solve runs whose results exist")
    a = ap.parse_args()
    if a.sets:
        make_sets()
        return
    missing = [n for s in SPREADS for n in set_names(s) if not (SCEN_DIR / f"{n}.json").exists()]
    if missing:
        print(f"scenario sets {missing} missing -> drawing them first")
        make_sets()
    if not a.table:
        solve(a.with_every, a.dry_run, a.force)
        if a.dry_run:
            return
    table()


if __name__ == "__main__":
    main()
