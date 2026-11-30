"""Question 3: scenario-based stochastic dynamic pricing SDP^ind.

The prices x_i,t are decided day-ahead and shared by all scenarios. In every scenario s each member's best response
to x_i is embedded through its KKT conditions (same construction as DP^ind in src/dp_variants.py).
The defaults reproduce the risk-neutral base model: expected community cost, expected budget balance and expected IR.
Variants add a CVaR objective, scenario-wise/chance requirements, and a hard/chance cap.

Examples:
  python -m src.q3_sdp --set expected --no-oos
  python -m src.q3_sdp --set IS_N5 --objective CVaR --gamma 0.5 --cvar-alpha 0.95
  python -m src.q3_sdp --set IS_N10 --requirements chance --epsilon 0.1
  python -m src.q3_sdp --set IS_N5 --requirements every_scenario --cap-mode every_scenario
  python -m src.q3_sdp --set IS_N5 --regularize-prices
  python -m src.q3_sdp --set IS_N10 --warm-start SDP_neutral_IS_N5   # start from the nested N = 5 solution
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path
import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB
from src.community_model import CommunityModel
from src.data_loader import CommunityData, load_community
from src.dp_variants import _build_member_kkt
from src.q3_evaluate import evaluate_prices, load_scenarios, ref_costs, scenario_members, summarize

OUT = Path(__file__).resolve().parent.parent / "results" / "base" / "Q3_SDP"
DP_BASE_PRICES = Path(__file__).resolve().parent.parent / "results" / "base" / "DP_base" / "DP_base_prices.csv"


def build_sdp(com: CommunityData, scenarios: list[dict] | None, set_name: str | None = None,
              objective: str = "E", gamma: float = 0.5, cvar_alpha: float = 0.95,
              requirements: str = "expected", cap_mode: str = "penalty_only", epsilon: float = 0.1,
              dual_bound: float = 30.0, slack_bound: float = 500.0) -> dict:
    """Build SDP^ind; scenarios=None is the deterministic expected-parameter case.

    Requirement chance constraints use one indicator per scenario jointly for no-deficit and all members' IR.
    Cap chance constraints use a separate indicator per scenario jointly over all 24 hours.
    """
    if objective not in {"E", "CVaR"}:
        raise ValueError("objective must be 'E' or 'CVaR'")
    if requirements not in {"expected", "every_scenario", "chance"}:
        raise ValueError("requirements must be 'expected', 'every_scenario', or 'chance'")
    if cap_mode not in {"penalty_only", "every_scenario", "chance"}:
        raise ValueError("cap_mode must be 'penalty_only', 'every_scenario', or 'chance'")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be between 0 and 1")
    if not 0.0 <= cvar_alpha < 1.0:
        raise ValueError("cvar_alpha must be in [0, 1)")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be between 0 and 1")

    ct = com.contract
    beta, alpha = ct.tariff_discount_ratio, ct.penalty_DKK_per_kWh
    cap = np.asarray(ct.capacity_limit_kW, dtype=float)
    p = np.asarray(com.energy_price, dtype=float)
    scen = scenarios if scenarios is not None else [None]
    ids = ["expected"] if scenarios is None else [s["id"] for s in scenarios]
    prob = [1.0] if scenarios is None else [float(s["probability"]) for s in scenarios]
    if not scen or any(not np.isfinite(pk) or pk <= 0.0 for pk in prob):
        raise ValueError("scenarios must have positive finite probabilities")
    if not np.isclose(sum(prob), 1.0, atol=1e-9):
        raise ValueError(f"scenario probabilities must sum to 1 (got {sum(prob):.12g})")
    cref = np.minimum(ref_costs(com, scenarios, set_name, "R"), ref_costs(com, scenarios, set_name, "I"))

    m = gp.Model("SDP_ind")
    # ---- first stage: one price vector per member, the same in every scenario (non-anticipativity)
    x = {d.consumer_id: {t: m.addVar(lb=float(p[t] - (1 - beta) * com.export_tariff),
                                     ub=float(p[t] + (1 - beta) * com.import_tariff + alpha),
                                     name=f"price_{d.consumer_id}_{t}") for t in range(24)}
         for d in com.members}

    # ---- second stage: every scenario gets its own copy of the members' KKT and of the community meter
    exp_cost, exp_budget = gp.LinExpr(), gp.LinExpr()
    exp_member = {cid: gp.LinExpr() for cid in x}
    per_scen = []
    req_indicators, cap_indicators = [], []
    for k, (s, pk) in enumerate(zip(scen, prob)):
        kkt = {d.consumer_id: _build_member_kkt(m, d, x[d.consumer_id], f"{d.consumer_id}_s{k}",
                                                dual_bound=dual_bound, slack_bound=slack_bound, tight_slacks=True)
               for d in scenario_members(com, s)}
        P_imp = m.addVars(24, lb=0.0, name=f"P_imp_s{k}")
        P_exp = m.addVars(24, lb=0.0, name=f"P_exp_s{k}")
        E = m.addVars(24, lb=0.0, name=f"exceed_s{k}")
        for t in range(24):
            net = gp.quicksum(q.primal[q.indices["import"][t]] - q.primal[q.indices["export"][t]] for q in kkt.values())
            m.addConstr(net == P_imp[t] - P_exp[t], name=f"balance_s{k}_{t}")
            m.addConstr(P_imp[t] - float(cap[t]) <= E[t], name=f"cap_s{k}_{t}")
            if cap_mode == "every_scenario":
                m.addConstr(P_imp[t] <= float(cap[t]), name=f"cap_hard_s{k}_{t}")
        meter = gp.quicksum(float(p[t]) * (P_imp[t] - P_exp[t])
                            + (1 - beta) * (com.import_tariff * P_imp[t] + com.export_tariff * P_exp[t])
                            + alpha * E[t] for t in range(24))
        private = gp.quicksum(q.private_cost for q in kkt.values())
        payments = gp.quicksum(q.payment_cost for q in kkt.values())   # = sum_t x_i,t * net_i,t (strong duality)
        cost = meter + private
        budget = payments - meter
        member_costs = {cid: q.total_cost for cid, q in kkt.items()}
        exp_cost += pk * cost
        exp_budget += pk * budget
        for cid, q in kkt.items():
            exp_member[cid] += pk * q.total_cost
        scenario = {"id": ids[k], "prob": pk, "kkt": kkt, "E": E, "P_imp": P_imp,
                    "meter": meter, "private": private, "payments": payments, "cost": cost,
                    "budget": budget, "member_costs": member_costs}
        if cap_mode == "chance":
            z = m.addVar(vtype=GRB.BINARY, name=f"cap_violation_s{k}")
            for t in range(24):
                m.addGenConstrIndicator(z, 0, P_imp[t], GRB.LESS_EQUAL, float(cap[t]),
                                        name=f"cap_chance_s{k}_{t}")
            cap_indicators.append(z)
            scenario["cap_indicator"] = z
        if requirements == "every_scenario":
            m.addConstr(budget >= 0.0, name=f"no_deficit_s{k}")
            for cid in x:
                m.addConstr(member_costs[cid] <= float(cref.loc[ids[k], cid]), name=f"IR_s{k}_{cid}")
        elif requirements == "chance":
            z = m.addVar(vtype=GRB.BINARY, name=f"requirement_violation_s{k}")
            m.addGenConstrIndicator(z, 0, budget, GRB.GREATER_EQUAL, 0.0, name=f"no_deficit_chance_s{k}")
            for cid in x:
                m.addGenConstrIndicator(z, 0, member_costs[cid], GRB.LESS_EQUAL,
                                        float(cref.loc[ids[k], cid]), name=f"IR_chance_s{k}_{cid}")
            req_indicators.append(z)
            scenario["requirements_indicator"] = z
        per_scen.append(scenario)

    # ---- requirements in expectation
    if requirements == "expected":
        m.addConstr(exp_budget == 0.0, name="budget_balance_expected")
        for cid in x:
            rhs = float(sum(pk * cref.loc[i, cid] for i, pk in zip(ids, prob)))
            m.addConstr(exp_member[cid] <= rhs, name=f"IR_expected_{cid}")
    if requirements == "chance":
        m.addConstr(gp.quicksum(pk * z for pk, z in zip(prob, req_indicators)) <= epsilon,
                    name="requirements_chance_probability")
    if cap_mode == "chance":
        m.addConstr(gp.quicksum(pk * z for pk, z in zip(prob, cap_indicators)) <= epsilon,
                    name="cap_chance_probability")

    cvar = None
    if objective == "CVaR" and gamma > 0.0:
        eta = m.addVar(lb=-GRB.INFINITY, name="cvar_eta")
        excess = [m.addVar(lb=0.0, name=f"cvar_excess_s{k}") for k in range(len(per_scen))]
        for k, (scenario, u) in enumerate(zip(per_scen, excess)):
            m.addConstr(u >= scenario["cost"] - eta, name=f"cvar_tail_s{k}")
        cvar = eta + gp.quicksum(s["prob"] * u for s, u in zip(per_scen, excess)) / (1.0 - cvar_alpha)
        model_objective = (1.0 - gamma) * exp_cost + gamma * cvar
    else:
        model_objective = exp_cost
    m.setObjective(model_objective, GRB.MINIMIZE)
    return {"model": m, "x": x, "scen": per_scen, "exp_cost": exp_cost, "cvar": cvar,
            "objective": model_objective, "cref": cref}


def lower_bound(com: CommunityData, scenarios: list[dict] | None) -> float:
    """Expected cost of central dispatch C in the scenarios: no pricing model can do better (valid cut)."""
    scen = scenarios if scenarios is not None else [None]
    prob = [1.0] if scenarios is None else [float(s["probability"]) for s in scenarios]
    return sum(pk * CommunityModel(dataclasses.replace(com, members=scenario_members(com, s)), "C").solve().objective
               for s, pk in zip(scen, prob))


def _number_tag(value: float) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "m")


def _c_dual_price_reference(x: dict[str, dict[int, gp.Var]]) -> dict[str, dict[int, float]]:
    """Load C's uniform internal prices and clip them to the SDP price bounds."""
    if not DP_BASE_PRICES.exists():
        raise FileNotFoundError(f"{DP_BASE_PRICES} is required for price regularization; "
                                "run `python main.py --DP-base` first")
    frame = pd.read_csv(DP_BASE_PRICES, index_col="hour")
    if "posted_price" not in frame or set(frame.index) != set(range(24)):
        raise ValueError(f"{DP_BASE_PRICES} must contain hours 0..23 and a posted_price column")
    reference = frame["posted_price"].reindex(range(24)).to_numpy(dtype=float)
    if not np.isfinite(reference).all():
        raise ValueError(f"{DP_BASE_PRICES} contains non-finite posted prices")
    return {
        cid: {t: float(np.clip(reference[t], price[t].LB, price[t].UB)) for t in range(24)}
        for cid, price in x.items()
    }


SOL_DIR = OUT / "solutions"


def _apply_warm_start(m: gp.Model, x: dict[str, dict[int, gp.Var]], source: str) -> dict:
    """Give Gurobi a MIP start from an earlier run, e.g. source = 'SDP_neutral_IS_N5' for an IS_N10 solve.

    Preferred: the full stage-1 solution saved by that run (solutions/<source>.sol). Variables are matched by
    name, and scenario k has the same names in every set, so a nested set (IS_N5 inside IS_N10) gets the prices
    and the complete solution of its first scenarios; Gurobi completes the rest. Fallback: <source>_prices.csv
    (prices only). A start that violates a constraint of the new model (e.g. expected budget balance over the
    larger set) is rejected by Gurobi and the solve simply proceeds without it.
    """
    m.update()
    sol, prices = SOL_DIR / f"{source}.sol", OUT / f"{source}_prices.csv"
    if sol.exists():
        by_name = {v.VarName: v for v in m.getVars()}
        n_set = 0
        for line in sol.read_text().splitlines():
            parts = line.split()
            if len(parts) != 2 or line.startswith("#"):
                continue
            v = by_name.get(parts[0])
            if v is not None:
                v.Start = float(parts[1])
                n_set += 1
        kind = "solution"
    elif prices.exists():
        frame = pd.read_csv(prices, index_col="hour")
        missing = set(x) - set(frame.columns)
        if missing:
            raise ValueError(f"{prices} has no prices for members {sorted(missing)}")
        for cid, xs in x.items():
            for t, v in xs.items():
                v.Start = float(frame.loc[t, cid])
        n_set = sum(len(xs) for xs in x.values())
        kind = "prices"
    else:
        raise FileNotFoundError(f"no warm start for '{source}': neither {sol} nor {prices} exists")
    print(f"warm start from {source} ({kind}): {n_set} of {m.NumVars} variables given a start value")
    return {"warm_start": source, "warm_start_kind": kind, "warm_start_vars_set": n_set}


def base_penalty() -> float:
    return float(load_community("base", day="d1").contract.penalty_DKK_per_kWh)


def run_name(set_name: str = "expected", objective: str = "E", gamma: float = 0.5, cvar_alpha: float = 0.95,
             requirements: str = "expected", cap_mode: str = "penalty_only", epsilon: float = 0.1,
             regularize_prices: bool = False, penalty: float | None = None, tag: str | None = None) -> str:
    """File/summary name of a run, e.g. SDP_E_chance_penalty_only_eps0p2_alpha3_IS_N5.
    penalty = None (or the contract's value) is the base case and adds no suffix, so old names are unchanged."""
    if tag is None:
        if objective == "E" and requirements == "expected" and cap_mode == "penalty_only":
            tag = "neutral"
        else:
            parts = [objective]
            if objective == "CVaR":
                parts.extend((f"g{_number_tag(gamma)}", f"a{_number_tag(cvar_alpha)}"))
            parts.extend((requirements, cap_mode))
            if requirements == "chance" or cap_mode == "chance":
                parts.append(f"eps{_number_tag(epsilon)}")
            tag = "_".join(parts)
    alpha_part = "" if penalty is None or np.isclose(penalty, base_penalty()) else f"_alpha{_number_tag(penalty)}"
    return f"SDP_{tag}{'_regCdual' if regularize_prices else ''}{alpha_part}_{set_name}"


def run_sdp(set_name: str = "expected", time_limit: float = 1800.0, gap: float = 1e-4,
            oos_set: str | None = "OOS_N100", tag: str | None = None,
            objective: str = "E", gamma: float = 0.5, cvar_alpha: float = 0.95,
            requirements: str = "expected", cap_mode: str = "penalty_only",
            epsilon: float = 0.1, regularize_prices: bool = False,
            regularization_tolerance: float = 1e-3, warm_start: str | None = None,
            penalty: float | None = None) -> dict:
    """penalty: alpha^DSO in DKK/kWh for a contract variation (None = the contract file's value). It changes the
    community cost, the C lower bound and the individual-contract benchmark I, so the R/I costs are cached under
    a set name with an _alpha suffix."""
    if not np.isfinite(regularization_tolerance) or regularization_tolerance < 0.0:
        raise ValueError("regularization_tolerance must be finite and nonnegative")
    OUT.mkdir(parents=True, exist_ok=True)
    com = load_community("base", day="d1")
    cache_suffix = ""
    if penalty is not None and not np.isclose(penalty, com.contract.penalty_DKK_per_kWh):
        if penalty < 0.0:
            raise ValueError("penalty must be nonnegative")
        com = dataclasses.replace(com, contract=dataclasses.replace(com.contract, penalty_DKK_per_kWh=float(penalty)))
        cache_suffix = f"_alpha{_number_tag(penalty)}"
    scenarios = None if set_name == "expected" else load_scenarios(set_name)
    name = run_name(set_name, objective, gamma, cvar_alpha, requirements, cap_mode, epsilon,
                    regularize_prices, penalty, tag)

    t0 = time.time()
    sdp = build_sdp(com, scenarios, None if scenarios is None else set_name + cache_suffix,
                    objective=objective, gamma=gamma, cvar_alpha=cvar_alpha,
                    requirements=requirements, cap_mode=cap_mode, epsilon=epsilon)
    m, x = sdp["model"], sdp["x"]
    lb = lower_bound(com, scenarios)
    m.addConstr(sdp["exp_cost"] >= lb - 1e-6, name="lower_bound_cut_from_C")       # speed-up
    ref: dict[str, dict[int, float]] = _c_dual_price_reference(x) if regularize_prices else {}
    build_s = time.time() - t0
    m.Params.MIPGap, m.Params.TimeLimit, m.Params.DualReductions = gap, time_limit, 0
    start_info = (_apply_warm_start(m, x, warm_start) if warm_start
                  else {"warm_start": "none", "warm_start_kind": "none", "warm_start_vars_set": 0})
    m.optimize()

    stage1_runtime = float(m.Runtime)
    stage1_status = m.Status
    stage1_gap = float(m.MIPGap) if m.SolCount else np.nan
    if m.SolCount:                       # full stage-1 solution, reusable as a warm start for a larger nested set
        SOL_DIR.mkdir(parents=True, exist_ok=True)
        m.write(str(SOL_DIR / f"{name}.sol"))
    row = {"model": name, "set": set_name, "objective": objective, "gamma": gamma,
           "cvar_alpha": cvar_alpha, "requirements": requirements, "cap_mode": cap_mode,
           "epsilon": epsilon, "price_regularized": False, "price_reference": "C_dual" if regularize_prices else "none",
           "regularization_tolerance_relative": regularization_tolerance if regularize_prices else np.nan,
           "regularization_tolerance_DKK": np.nan, "stage1_status": stage1_status,
           "regularization_status": "not_requested" if not regularize_prices else "not_run",
           "stage1_solve_s": stage1_runtime, "regularization_solve_s": 0.0,
           "solve_s": stage1_runtime, "n_scenarios": len(sdp["scen"]), "status": stage1_status,
           "build_s": build_s, "n_vars": m.NumVars, "n_sos": m.NumSOS,
           "stage1_mip_gap": stage1_gap, "regularization_mip_gap": np.nan,
           "lower_bound_C_DKK": lb, "penalty_DKK_per_kWh": float(com.contract.penalty_DKK_per_kWh),
           "time_limit_s": time_limit, **start_info}
    if m.SolCount == 0:
        print(f"{name}: no solution (status {m.Status})")
        return row
    stage1_objective = float(sdp["objective"].getValue())
    row["stage1_objective_value_DKK"] = stage1_objective
    regularization_distance = np.nan
    if regularize_prices:
        objective_tolerance = regularization_tolerance * abs(stage1_objective)
        row["regularization_tolerance_DKK"] = objective_tolerance
        m.addConstr(sdp["objective"] <= stage1_objective + objective_tolerance, name="keep_stage1_objective")
        distance = {}
        for cid, price in x.items():
            for t, variable in price.items():
                d = m.addVar(lb=0.0, name=f"price_deviation_{cid}_{t}")
                m.addConstr(d >= variable - ref[cid][t], name=f"price_deviation_pos_{cid}_{t}")
                m.addConstr(d >= ref[cid][t] - variable, name=f"price_deviation_neg_{cid}_{t}")
                d.Start = abs(variable.X - ref[cid][t])
                distance[cid, t] = d
        m.setObjective(gp.quicksum(distance.values()), GRB.MINIMIZE)
        remaining = max(0.0, time_limit - stage1_runtime)
        if remaining > 1e-3:
            m.Params.TimeLimit = remaining
            m.optimize()
            row["regularization_solve_s"] = float(m.Runtime)
            row["regularization_mip_gap"] = float(m.MIPGap) if m.SolCount else np.nan
            row["regularization_status"] = m.Status
            row["status"] = m.Status
            row["solve_s"] = stage1_runtime + float(m.Runtime)
            if m.SolCount == 0:
                raise RuntimeError(f"{name}: price-regularization stage returned no feasible solution")
            row["price_regularized"] = True
            regularization_distance = float(sum(v.X for v in distance.values()))
        else:
            row["regularization_status"] = "not_run_time_limit"
            print(f"{name}: stage 1 used the full time limit; retaining its solution without regularizing prices")
    final_objective = float(sdp["objective"].getValue())
    if regularize_prices and not row["price_regularized"]:
        regularization_distance = float(sum(abs(x[cid][t].X - ref[cid][t])
                                            for cid in x for t in range(24)))
    row.update({"objective_value_DKK": final_objective,
                "in_sample_expected_cost_DKK": sdp["exp_cost"].getValue(),
                "in_sample_cvar_DKK": np.nan if sdp["cvar"] is None else sdp["cvar"].getValue(),
                "price_deviation_sum_DKK_per_kWh": regularization_distance,
                "mip_gap": stage1_gap, "n_vars": m.NumVars, "n_sos": m.NumSOS})
    prices = {cid: np.array([xs[t].X for t in range(24)]) for cid, xs in x.items()}
    pd.DataFrame(prices, index=pd.Index(range(24), name="hour")).to_csv(OUT / f"{name}_prices.csv")
    ins_rows = []
    for s in sdp["scen"]:
        member_values = {cid: float(expr.getValue()) for cid, expr in s["member_costs"].items()}
        member_shortfalls = {cid: max(0.0, value - float(sdp["cref"].loc[s["id"], cid]))
                             for cid, value in member_values.items()}
        actual_exceedance = [max(0.0, s["P_imp"][t].X - float(com.contract.capacity_limit_kW[t]))
                             for t in range(24)]
        ins_row = {"scenario": s["id"], "probability": s["prob"],
                   "community_cost_DKK": float(s["cost"].getValue()),
                   "budget_DKK": float(s["budget"].getValue()),
                   "exceedance_kWh": sum(actual_exceedance),
                   "hours_above_cap": sum(v > 1e-6 for v in actual_exceedance),
                   "IR_violations": sum(v > 1e-3 for v in member_shortfalls.values()),
                   "IR_shortfall_total_DKK": sum(member_shortfalls.values()),
                   "IR_shortfall_max_DKK": max(member_shortfalls.values(), default=0.0)}
        for indicator_key, column in (("requirements_indicator", "requirements_scenario_flagged"),
                                      ("cap_indicator", "cap_scenario_flagged")):
            if indicator_key in s:
                ins_row[column] = int(round(s[indicator_key].X))
        ins_rows.append(ins_row)
    ins = pd.DataFrame(ins_rows)
    ins.to_csv(OUT / f"{name}_in_sample.csv", index=False)
    print(f"\n{name}: objective {final_objective:.3f} (stage 1 {stage1_objective:.3f}), "
          f"expected cost {row['in_sample_expected_cost_DKK']:.3f} (lower bound C {lb:.3f}), "
          f"stage-1 gap {stage1_gap:.2%}, build {build_s:.0f} s + solve {row['solve_s']:.0f} s")
    if regularize_prices:
        status = row["regularization_status"]
        gap_text = (f", gap {row['regularization_mip_gap']:.2%}"
                    if pd.notna(row["regularization_mip_gap"]) else "")
        print(f"price deviation from C duals: {regularization_distance:.4f} DKK/kWh "
              f"(regularization status {status}{gap_text})")

    if oos_set:                                                   # out-of-sample test with the same tester as M^D
        df, mem = evaluate_prices(com, prices, load_scenarios(oos_set), oos_set + cache_suffix)
        df.to_csv(OUT / f"{name}_on_{oos_set}.csv")
        mem.to_csv(OUT / f"{name}_on_{oos_set}_members.csv", index=False)
        row.update({f"oos_{k}": v for k, v in summarize(df).items()})
        print(pd.Series(summarize(df)).round(3).to_string())
    path = OUT / "SDP_summary.csv"
    table = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        table = pd.concat([old[old["model"] != name], table], ignore_index=True)
    table.to_csv(path, index=False)
    return row


def refresh_oos_summary(oos_set: str = "OOS_N100") -> pd.DataFrame:
    """Recompute the oos_* columns of SDP_summary.csv from the saved <model>_on_<oos_set>.csv files.

    No model is re-solved: only summarize() is re-applied, e.g. after a new metric was added to it."""
    path = OUT / "SDP_summary.csv"
    table = pd.read_csv(path)
    for i, name in table["model"].items():
        f = OUT / f"{name}_on_{oos_set}.csv"
        if f.exists():
            for k, v in summarize(pd.read_csv(f, index_col="scenario")).items():
                table.loc[i, f"oos_{k}"] = v
    table.to_csv(path, index=False)
    return table


if __name__ == "__main__":
    import sys
    if "--refresh-summary" in sys.argv:
        refresh_oos_summary()
        sys.exit(0)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="expected", help="expected (validation, N = 1) | IS_N5 | IS_N10 | IS_N10_cv")
    ap.add_argument("--time", type=float, default=1800.0, help="time limit in seconds")
    ap.add_argument("--no-oos", action="store_true", help="skip the out-of-sample test")
    ap.add_argument("--objective", choices=("E", "CVaR"), default="E", help="community-cost objective")
    ap.add_argument("--gamma", type=float, default=0.5, help="weight on CVaR in the mixed objective")
    ap.add_argument("--cvar-alpha", type=float, default=0.95, help="CVaR confidence level")
    ap.add_argument("--requirements", choices=("expected", "every_scenario", "chance"), default="expected",
                    help="budget no-deficit and IR satisfaction mode")
    ap.add_argument("--cap-mode", choices=("penalty_only", "every_scenario", "chance"), default="penalty_only",
                    help="cap treatment")
    ap.add_argument("--epsilon", type=float, default=0.1, help="allowed in-sample scenario violation probability")
    ap.add_argument("--regularize-prices", action="store_true",
                    help="after optimizing cost, choose the closest prices to saved C dual prices")
    ap.add_argument("--regularization-tolerance", type=float, default=1e-3,
                    help="relative allowed increase in stage-1 objective (default 0.001)")
    ap.add_argument("--warm-start", default=None, metavar="RUN",
                    help="MIP start from an earlier run, e.g. SDP_neutral_IS_N5 (its saved .sol, else its prices)")
    ap.add_argument("--penalty", type=float, default=None,
                    help="contract penalty alpha^DSO in DKK/kWh (default: the contract file's value)")
    a = ap.parse_args()
    run_sdp(a.set, a.time, oos_set=None if a.no_oos else "OOS_N100",
            objective=a.objective, gamma=a.gamma, cvar_alpha=a.cvar_alpha,
            requirements=a.requirements, cap_mode=a.cap_mode, epsilon=a.epsilon,
            regularize_prices=a.regularize_prices,
            regularization_tolerance=a.regularization_tolerance, warm_start=a.warm_start,
            penalty=a.penalty)