"""Question 3, numerical experiments E1-E4 on the stochastic pricing model SDP (src/q3_sdp.py).

E1  N study: risk-neutral SDP^E on nested in-sample sets N = 1 (expected), 2, 3, 5, 10, plus the second draw IS_N10_cv.
E2  epsilon study: chance-constrained requirements (no deficit + IR of every member, jointly per scenario),
    epsilon in {0, 0.1, 0.2, 0.3, 0.5} on IS_N10 and {0, 0.2, 0.4} on IS_N5 (epsilon = 0 is "every scenario").
E3  CVaR weight: gamma in {0.5, 1} (gamma = 0 is the neutral run of E1), CVaR level 0.8, on IS_N10.
E4  penalty level alpha^DSO in {1, 3, 10, 30} DKK/kWh: baseline (theta = 1), neutral, chance (epsilon 0), CVaR (gamma 0.5), IS_N5.

All runs are evaluated on the same out-of-sample set OOS_N100. Hypotheses H1-H11 were stated before any run.
Runs already in results/base/Q3_SDP/SDP_summary.csv are skipped, so the sweep can be stopped and resumed.
A log of every attempt is kept in results/base/Q3_SDP/sweep/q3_sweep_runs.csv (experiment -> run name).

    python -m src.q3_sweep --dry-run          # list the runs and which are already done
    python -m src.q3_sweep --exp E1           # run one experiment
    python -m src.q3_sweep                    # run all, in the order E1, E2 (N5), E4, E2 (N10), E3
"""
from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

import pandas as pd

from src.q3_scenarios import OUT as SCEN_DIR, save_nested
from src.q3_sdp import OUT, run_name, run_sdp

SWEEP_DIR = OUT / "sweep"
LOG = SWEEP_DIR / "q3_sweep_runs.csv"
OOS = "OOS_N100"
TIME_N10 = 3600.0           # 60 min for the 10-scenario sets
TIME_DEFAULT = 1800.0       # 30 min otherwise
CVAR_LEVEL = 0.8            # N = 10: the 2 worst scenarios; N = 5: the worst one


def _run(exp: str, label: str, set_name: str, **kw) -> dict:
    return {"exp": exp, "label": label, "set": set_name, **kw}


def experiments() -> list[dict]:
    runs = []
    # E1: N study (neutral). IS_N2, IS_N3, IS_N5 are the first scenarios of IS_N10.
    for s, n in (("expected", 1), ("IS_N2", 2), ("IS_N3", 3), ("IS_N5", 5), ("IS_N10", 10), ("IS_N10_cv", 10)):
        runs.append(_run("E1", f"N={n}{' (cv)' if s.endswith('cv') else ''}", s))
    # E2 on IS_N5 (cheap first)
    for eps in (0.0, 0.2, 0.4):
        runs.append(_run("E2", f"eps={eps}", "IS_N5", requirements="chance", epsilon=eps))
    # E4: penalty level, IS_N5. The deterministic baseline M^D (theta = 1, same requirements) is re-solved at every
    # alpha, so the value of modelling the uncertainty can be read against the penalty level. The chance model uses
    # epsilon = 0, the best setting of E2 (a larger epsilon only loses robustness, at no in-sample saving).
    for alpha in (1.0, 3.0, 10.0, 30.0):
        runs.append(_run("E4", f"baseline alpha={alpha:g}", "expected", penalty=alpha))
        runs.append(_run("E4", f"neutral alpha={alpha:g}", "IS_N5", penalty=alpha))
        runs.append(_run("E4", f"chance eps=0 alpha={alpha:g}", "IS_N5", requirements="chance", epsilon=0.0,
                         penalty=alpha))
        runs.append(_run("E4", f"CVaR g=0.5 alpha={alpha:g}", "IS_N5", objective="CVaR", gamma=0.5,
                         cvar_alpha=CVAR_LEVEL, penalty=alpha))
    # E2 on IS_N10. A solution at a smaller epsilon is feasible for a larger one, so each run starts from the
    # previous epsilon (without a start, eps 0.3 and 0.5 found no incumbent in 60 min).
    eps_grid = (0.0, 0.1, 0.2, 0.3, 0.5)
    for j, eps in enumerate(eps_grid):
        prev = [run_name("IS_N10", requirements="chance", epsilon=e) for e in reversed(eps_grid[:j])]
        runs.append(_run("E2", f"eps={eps}", "IS_N10", requirements="chance", epsilon=eps, warm_from=prev))
    # E3: CVaR weight on IS_N10 (gamma = 0 is the E1 neutral IS_N10 run). Same constraints as the neutral model,
    # so its solution is a feasible start (Gurobi completes the CVaR variables).
    neutral10 = run_name("IS_N10")
    for g in (0.5, 1.0):
        prev = [run_name("IS_N10", objective="CVaR", gamma=0.5, cvar_alpha=CVAR_LEVEL)] if g > 0.5 else []
        runs.append(_run("E3", f"gamma={g}", "IS_N10", objective="CVaR", gamma=g, cvar_alpha=CVAR_LEVEL,
                         warm_from=prev + [neutral10]))
    return runs


def _warm_start(r: dict) -> str | None:
    """First candidate run whose saved solution exists (None = cold start)."""
    from src.q3_sdp import SOL_DIR
    return next((w for w in r.get("warm_from", []) if (SOL_DIR / f"{w}.sol").exists()), None)


def _kwargs(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in {"exp", "label", "set", "warm_from"}}


def _name(r: dict) -> str:
    return run_name(r["set"], **_kwargs(r))


def _done() -> set[str]:
    path = OUT / "SDP_summary.csv"
    if not path.exists():
        return set()
    s = pd.read_csv(path)
    ok = s["objective_value_DKK"].notna()
    if "oos_cost_mean_DKK" in s:
        ok &= s["oos_cost_mean_DKK"].notna()
    return set(s.loc[ok, "model"])


def _ensure_sets(runs: list[dict]) -> None:
    for name, n in (("IS_N2", 2), ("IS_N3", 3)):
        if any(r["set"] == name for r in runs) and not (SCEN_DIR / f"{name}.json").exists():
            print(f"creating {name} = first {n} scenarios of IS_N10 -> {save_nested(name, n)}")


def _log(entry: dict) -> None:
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([entry])
    if LOG.exists():
        old = pd.read_csv(LOG)
        table = pd.concat([old[old["model"] != entry["model"]], table], ignore_index=True)
    table.to_csv(LOG, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", default=None, help="experiments to run (E1 E2 E3 E4); default all")
    ap.add_argument("--dry-run", action="store_true", help="list the runs without solving")
    ap.add_argument("--force", action="store_true", help="re-run runs that are already in SDP_summary.csv")
    a = ap.parse_args()

    runs = [r for r in experiments() if a.exp is None or r["exp"] in a.exp]
    done = _done()
    print(f"{len(runs)} runs; already done: {sum(_name(r) in done for r in runs)}")
    for r in runs:
        tl = TIME_N10 if r["set"].startswith("IS_N10") else TIME_DEFAULT
        state = "done" if _name(r) in done and not a.force else f"to run (limit {tl / 60:.0f} min)"
        print(f"  {r['exp']}  {r['set']:<10} {r['label']:<28} {_name(r):<60} {state}")
    if a.dry_run:
        return
    _ensure_sets(runs)
    for r in runs:
        name = _name(r)
        if name in done and not a.force:
            _log({"exp": r["exp"], "label": r["label"], "set": r["set"], "model": name, "result": "already_done"})
            continue
        tl = TIME_N10 if r["set"].startswith("IS_N10") else TIME_DEFAULT
        print(f"\n=== {r['exp']} {r['label']} on {r['set']}: {name} (time limit {tl:.0f} s) ===", flush=True)
        t0 = time.time()
        entry = {"exp": r["exp"], "label": r["label"], "set": r["set"], "model": name}
        try:
            ws = _warm_start(r)
            entry["warm_start"] = ws or "none"
            row = run_sdp(r["set"], tl, oos_set=OOS, warm_start=ws, **_kwargs(r))
            solved = "objective_value_DKK" in row
            entry.update(result="solved" if solved else "no_solution", status=row.get("status"),
                         solve_s=row.get("solve_s"), mip_gap=row.get("stage1_mip_gap"))
        except Exception as exc:                        # keep the sweep going; the error is in the log
            traceback.print_exc()
            entry.update(result="error", error=repr(exc))
        entry["wall_s"] = time.time() - t0
        _log(entry)
        print(f"--- {name}: {entry['result']} in {entry['wall_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
