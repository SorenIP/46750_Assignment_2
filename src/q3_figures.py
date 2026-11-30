"""Question 3: report figures of the four studies, read from results/base/Q3_SDP (nothing is re-solved).

  fig_q3_oos_distribution  N = 10 variants on OOS_N100: cost distribution, per-scenario cost against the best
                           variant (paired, common random numbers) and the members' IR shortfall
  fig_q3_eps_target        epsilon study: targeted (in-sample) vs achieved (out-of-sample) violation share,
                           against y = epsilon, and the magnitude of the violations; N = 5 and N = 10
  fig_q3_N_study           N study (risk-neutral SDP^E): in- vs out-of-sample cost, requirements, solution time
  fig_q3_alpha             penalty study (N = 5): cap exceedance and IR shortfall against alpha^DSO

Run: python -m src.q3_figures          (writes .pdf and .png next to the results)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.q3_sdp import OUT  # noqa: E402

FIG_DIR = OUT / "figures"
TOL_IR, TOL_BUDGET = 1e-3, 1e-6

# one colour per model family, fixed across every figure; grey = deterministic baseline (a reference, not a series)
INK, MUTED, GRID = "#191919", "#666666", "#e4e3df"
COL = {"baseline": "#8c8c8c", "E": "#257de0", "CC": "#f47230", "CVaR": "#00b894"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def summary() -> pd.DataFrame:
    s = pd.read_csv(OUT / "SDP_summary.csv").set_index("model")
    s["penalty_DKK_per_kWh"] = s["penalty_DKK_per_kWh"].fillna(10.0)     # runs before the column existed: base
    return s


def oos(model: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{model}_on_OOS_N100.csv", index_col="scenario")


def ins(model: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{model}_in_sample.csv")


def violated(df: pd.DataFrame) -> pd.Series:
    """Joint requirement violation per scenario: a deficit or any member's IR shortfall (what SDP^CC constrains)."""
    return (df["budget_DKK"] < -TOL_BUDGET) | (df["IR_violations"] > 0)


def _label_log_ticks(ax) -> None:
    """Log y-axis with labelled 2x and 5x minor ticks, plain numbers (a single decade would show one label)."""
    from matplotlib.ticker import FuncFormatter, LogLocator
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2.0, 5.0)))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(fmt)
    ax.tick_params(axis="y", which="minor", labelsize=7)


def save(fig, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}")
    plt.close(fig)
    print(f"saved {FIG_DIR / stem}.pdf (+ .png)")


# ------------------------------------------------------------------------------------------------ figure 1
VARIANTS_N10 = [  # (label, model, family, filled)
    ("$\\mathcal{DP}$ (θ=1)", "SDP_neutral_expected", "baseline", True),
    ("$\\mathcal{SDP}^{E}$", "SDP_neutral_IS_N10", "E", True),
    ("$\\mathcal{SDP}^{CC}$ ε=0", "SDP_E_chance_penalty_only_eps0_IS_N10", "CC", True),
    ("$\\mathcal{SDP}^{CC}$ ε=0.2", "SDP_E_chance_penalty_only_eps0p2_IS_N10", "CC", False),
    ("$\\mathcal{SDP}^{CVaR}$ γ=0.5", "SDP_CVaR_g0p5_a0p8_expected_penalty_only_IS_N10", "CVaR", True),
    ("$\\mathcal{SDP}^{CVaR}$ γ=1", "SDP_CVaR_g1_a0p8_expected_penalty_only_IS_N10", "CVaR", False),
]


def _strip(ax, k: int, values: np.ndarray, family: str, filled: bool, rng) -> None:
    x = k + rng.uniform(-0.18, 0.18, len(values))
    ax.scatter(x, values, s=10, linewidths=0.8, alpha=0.75, zorder=3,
               facecolors=COL[family] if filled else "white", edgecolors=COL[family])


def fig_oos_distribution() -> None:
    data = {m: oos(m) for _, m, _, _ in VARIANTS_N10}
    cost = pd.DataFrame({m: d["community_cost_DKK"] for m, d in data.items()})
    regret = cost.sub(cost.min(axis=1), axis=0)              # per scenario, against the best variant of that day
    labels = [lab for lab, *_ in VARIANTS_N10]
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=False)
    ax = axes[0]
    bp = ax.boxplot([cost[m] for _, m, _, _ in VARIANTS_N10], vert=False, widths=0.55, showfliers=False,
                    patch_artist=True, medianprops={"color": INK, "linewidth": 1.4},
                    whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    for patch, (_, _, fam, filled) in zip(bp["boxes"], VARIANTS_N10):
        patch.set(facecolor=COL[fam] if filled else "white", edgecolor=COL[fam], alpha=0.35 if filled else 1.0)
    for k, (_, m, fam, filled) in enumerate(VARIANTS_N10, start=1):
        ax.scatter(cost[m].mean(), k, marker="D", s=22, color=INK, zorder=4)
    ax.set_yticks(range(1, len(labels) + 1), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Community cost per day [DKK]")
    ax.set_title("(a) Cost distribution, 100 OOS days\n(box: quartiles, whiskers 1.5 IQR, ◆ mean)", loc="left")

    ax = axes[1]
    for k, (_, m, fam, filled) in enumerate(VARIANTS_N10, start=1):
        y = k + rng.uniform(-0.18, 0.18, len(regret))
        ax.scatter(regret[m], y, s=10, linewidths=0.8, alpha=0.75, zorder=3,
                   facecolors=COL[fam] if filled else "white", edgecolors=COL[fam])
    worst = regret.max(axis=1).idxmax()
    pen = data["SDP_neutral_IS_N10"].loc[worst, "penalty_DKK"]
    ax.annotate(f"day {worst}: cap exceeded\n(penalty {pen:.0f} DKK)", xy=(regret.loc[worst, "SDP_neutral_IS_N10"], 2),
                xytext=(7.5, 3.4), fontsize=7.5, color=MUTED,
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlim(left=-0.02)
    ax.set_yticks(range(1, len(labels) + 1), [])
    ax.invert_yaxis()
    ax.set_xlabel("Cost − best variant on the same day [DKK] (symlog)")
    ax.set_title("(b) Paired difference: same 100 days", loc="left")

    ax = axes[2]
    for k, (_, m, fam, filled) in enumerate(VARIANTS_N10, start=1):
        v = data[m]["IR_shortfall_total_DKK"].to_numpy()
        y = k + rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(v, y, s=10, linewidths=0.8, alpha=0.75, zorder=3,
                   facecolors=COL[fam] if filled else "white", edgecolors=COL[fam])
        ax.scatter(v.mean(), k, marker="D", s=22, color=INK, zorder=4)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(left=-0.001)
    ax.set_yticks(range(1, len(labels) + 1), [])
    ax.invert_yaxis()
    ax.set_xlabel("Sum of members' IR shortfall per day [DKK] (symlog)")
    ax.set_title("(c) Who pays: members' IR losses (◆ mean)", loc="left")
    fig.suptitle("N = 10, OOS_N100: the cost distributions coincide; the models differ in a few days "
                 "and in what the members lose", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_q3_oos_distribution")


# ------------------------------------------------------------------------------------------------ figure 2
EPS = {5: [0.0, 0.2, 0.4], 10: [0.0, 0.1, 0.2]}


def _eps_model(n: int, eps: float) -> str:
    tag = f"{eps:g}".replace(".", "p")
    return f"SDP_E_chance_penalty_only_eps{tag}_IS_N{n}"


def fig_eps_target() -> None:
    s = summary()
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.0), sharex="col")
    for col, n in enumerate((5, 10)):
        eps = EPS[n]
        models = [_eps_model(n, e) for e in eps]
        neutral = f"SDP_neutral_IS_N{n}"
        is_share = [violated(ins(m)).mean() for m in models]
        oos_share = [violated(oos(m)).mean() for m in models]
        xmax = eps[-1] + 0.05
        ax = axes[0, col]
        ax.plot([0, xmax], [0, xmax], ls="--", color=MUTED, lw=1.2, label="target y = ε")
        ref = violated(oos(neutral)).mean()
        ax.axhline(ref, color=COL["E"], lw=1.2, ls=":", label="$\\mathcal{SDP}^{E}$ (in expectation), OOS")
        ax.plot(eps, is_share, marker="o", mfc="white", color=COL["CC"], lw=1.4, label="$\\mathcal{SDP}^{CC}$ in-sample (targeted)")
        ax.plot(eps, oos_share, marker="o", color=COL["CC"], label="$\\mathcal{SDP}^{CC}$ out-of-sample (achieved)")
        for e, v in zip(eps, oos_share):
            ax.annotate(f"{v:.2f}", (e, v), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=7.5)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlim(-0.02, xmax)
        ax.set_title(f"N = {n}: share of OOS days with a deficit or an IR loss", loc="left")
        if col == 0:
            ax.set_ylabel("Violation share")
        ax.text(eps[1], eps[1] + 0.06, "in-sample = ε exactly", fontsize=7.5, color=MUTED, ha="center")

        ax = axes[1, col]
        ir = [oos(m)["IR_shortfall_total_DKK"].mean() for m in models]
        deficit = [(-oos(m)["budget_DKK"]).clip(lower=0).mean() for m in models]
        ax.plot(eps, ir, marker="o", color=COL["CC"], label="$\\mathcal{SDP}^{CC}$ members' IR shortfall")
        ax.plot(eps, deficit, marker="s", color=COL["CC"], ls="--", mfc="white", label="$\\mathcal{SDP}^{CC}$ manager's deficit")
        ref_ir = oos(neutral)["IR_shortfall_total_DKK"].mean()
        ref_def = (-oos(neutral)["budget_DKK"]).clip(lower=0).mean()
        ax.axhline(ref_ir, color=COL["E"], lw=1.2, ls=":", label="$\\mathcal{SDP}^{E}$ IR shortfall")
        ax.axhline(ref_def, color=COL["E"], lw=1.2, ls=(0, (1, 3)), label="$\\mathcal{SDP}^{E}$ deficit")
        lab = {"fontsize": 7.5, "color": COL["E"], "ha": "right", "textcoords": "offset points",
               "bbox": {"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none"}}
        if abs(np.log(ref_ir / ref_def)) < 0.15:
            ax.annotate(f"$\\mathcal{{SDP}}^{{E}}$: IR ≈ deficit ≈ {ref_ir:.1f}", (xmax, ref_ir),
                        xytext=(-2, 4), va="bottom", **lab)
        else:
            hi, lo = max(ref_ir, ref_def), min(ref_ir, ref_def)
            ax.annotate(f"$\\mathcal{{SDP}}^{{E}}$ {'IR' if hi == ref_ir else 'deficit'} {hi:.1f}", (xmax, hi),
                        xytext=(-2, 4), va="bottom", **lab)
            ax.annotate(f"$\\mathcal{{SDP}}^{{E}}$ {'IR' if lo == ref_ir else 'deficit'} {lo:.1f}", (xmax, lo),
                        xytext=(-2, -4), va="top", **lab)
        ax.set_yscale("log")
        _label_log_ticks(ax)
        ax.set_ylim(top=max(ref_ir, ref_def) * 3.0)
        ax.set_xlabel("ε (allowed share of violating in-sample scenarios)")
        ax.set_xticks(eps)
        ax.set_title(f"N = {n}: size of the violations, OOS mean", loc="left")
        if col == 0:
            ax.set_ylabel("DKK per day (log)")
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h1, l1 = axes[1, 0].get_legend_handles_labels()
    fig.suptitle("ε study ($\\mathcal{SDP}^{CC}$, joint over budget and all members): the frequency misses the target; "
                 "the size stays far below $\\mathcal{SDP}^{E}$", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(h0 + h1[:2], l0 + l1[:2], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=7.5)
    save(fig, "fig_q3_eps_target")


# ------------------------------------------------------------------------------------------------ figure 3
N_SETS = [(1, "expected"), (2, "IS_N2"), (3, "IS_N3"), (5, "IS_N5"), (10, "IS_N10")]


def fig_N_study() -> None:
    s = summary()
    ns = [n for n, _ in N_SETS]
    rows = [s.loc[f"SDP_neutral_{name}"] for _, name in N_SETS]
    cv = s.loc["SDP_neutral_IS_N10_cv"]
    base = oos("SDP_neutral_expected")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    ax = axes[0]
    ax.plot(ns, [r["in_sample_expected_cost_DKK"] for r in rows], marker="o", mfc="white", color=COL["E"],
            lw=1.4, label="in-sample expected cost (= bound $\\mathcal{C}$)")
    ax.plot(ns, [r["oos_cost_mean_DKK"] for r in rows], marker="o", color=COL["E"], label="OOS mean cost")
    ax.scatter([10], [cv["in_sample_expected_cost_DKK"]], marker="^", facecolors="white", edgecolors=COL["E"],
               s=40, zorder=4, label="second draw N = 10 (in / OOS)")
    ax.scatter([10], [cv["oos_cost_mean_DKK"]], marker="^", color=COL["E"], s=40, zorder=4)
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("N in-sample scenarios")
    ax.set_ylabel("DKK per day")
    ax.set_title("(a) In-sample cost follows the drawn sample;\nOOS cost is flat", loc="left")
    ax.legend(loc="upper left", fontsize=7)

    ax = axes[1]
    ax.plot(ns, [r["oos_IR_shortfall_total_mean_DKK"] for r in rows], marker="o", color=COL["E"],
            label="members' IR shortfall")
    ax.plot(ns, [(-oos(f"SDP_neutral_{name}")["budget_DKK"]).clip(lower=0).mean() for _, name in N_SETS],
            marker="s", mfc="white", ls="--", color=COL["E"], label="manager's deficit")
    ax.plot([10], [s.loc["SDP_E_chance_penalty_only_eps0_IS_N10", "oos_IR_shortfall_total_mean_DKK"]],
            marker="o", color=COL["CC"], ls="none", label="$\\mathcal{SDP}^{CC}$ ε=0, IR (reference)")
    ax.plot([5], [s.loc["SDP_E_chance_penalty_only_eps0_IS_N5", "oos_IR_shortfall_total_mean_DKK"]],
            marker="o", color=COL["CC"], ls="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("N in-sample scenarios")
    ax.set_ylabel("OOS mean, DKK per day (log)")
    ax.set_title("(b) Requirements in expectation do not\nconverge with N", loc="left")
    ax.legend(loc="lower left", fontsize=7)

    ax = axes[2]
    ax.plot(ns, [r["solve_s"] for r in rows], marker="o", color=COL["E"], label="$\\mathcal{SDP}^{E}$")
    ax.scatter([10], [cv["solve_s"]], marker="^", color=COL["E"], s=40, zorder=4)
    ax.plot([5, 10], [s.loc[_eps_model(n, 0.0), "solve_s"] for n in (5, 10)], marker="o", color=COL["CC"],
            label="$\\mathcal{SDP}^{CC}$ ε=0")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("N in-sample scenarios")
    ax.set_ylabel("Solution time [s] (log)")
    ax.set_title("(c) Each scenario adds a KKT copy\nper member", loc="left")
    ax.legend(loc="upper left", fontsize=7)
    fig.suptitle(f"N study ($\\mathcal{{SDP}}^{{E}}$, nested sets, same OOS_N100); baseline $\\mathcal{{DP}}$ OOS mean "
                 f"{base['community_cost_DKK'].mean():.2f} DKK", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_q3_N_study")


# ------------------------------------------------------------------------------------------------ figure 4
ALPHAS = [1.0, 3.0, 10.0, 30.0]


def _alpha_model(kind: str, a: float) -> str:
    suffix = "" if a == 10.0 else f"_alpha{a:g}"
    return {"baseline": f"SDP_neutral{suffix}_expected", "E": f"SDP_neutral{suffix}_IS_N5",
            "CC": f"SDP_E_chance_penalty_only_eps0{suffix}_IS_N5",
            "CVaR": f"SDP_CVaR_g0p5_a0p8_expected_penalty_only{suffix}_IS_N5"}[kind]


def fig_alpha() -> None:
    s = summary()
    names = {"baseline": "$\\mathcal{DP}$ (θ=1)", "E": "$\\mathcal{SDP}^{E}$", "CC": "$\\mathcal{SDP}^{CC}$ ε=0",
             "CVaR": "$\\mathcal{SDP}^{CVaR}$ γ=0.5"}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for kind in ("baseline", "E", "CC", "CVaR"):
        rows = [s.loc[_alpha_model(kind, a)] for a in ALPHAS]
        style = {"color": COL[kind], "marker": "o", "label": names[kind],
                 "lw": 1.4 if kind == "baseline" else 2, "ls": "--" if kind == "baseline" else "-"}
        axes[0].plot(ALPHAS, [r["oos_P_cap_exceeded"] for r in rows], **style)
        axes[1].plot(ALPHAS, [r["oos_IR_shortfall_total_mean_DKK"] for r in rows], **style)
        axes[2].plot(ALPHAS, [r["oos_P_budget_deficit"] for r in rows], **style)
    titles = ["(a) Days above the cap", "(b) Members' IR shortfall, OOS mean", "(c) Days with a budget deficit"]
    ylabels = ["Share of OOS days", "DKK per day (log)", "Share of OOS days"]
    for ax, t, yl in zip(axes, titles, ylabels):
        ax.set_xscale("log")
        ax.set_xticks(ALPHAS, [f"{a:g}" for a in ALPHAS])
        ax.set_xlabel("Cap penalty $\\alpha^{DSO}$ [DKK/kWh] (base case: 10)")
        ax.set_title(t, loc="left")
        ax.set_ylabel(yl)
    axes[1].set_yscale("log")
    _label_log_ticks(axes[1])
    axes[0].set_ylim(-0.03, 1.05)
    axes[2].set_ylim(-0.03, 1.05)
    axes[1].legend(loc="lower right", fontsize=7)
    axes[0].text(4.0, 0.75, "models coincide, except\n$\\mathcal{SDP}^{CVaR}$ at 10 (0.08)", fontsize=7.5, color=MUTED)
    fig.suptitle("Cap-penalty study (N = 5, OOS_N100): once the cap is enforced ($\\alpha^{DSO}$ ≥ 10), only "
                 "$\\mathcal{SDP}^{CC}$ keeps the members' losses small", x=0.01, ha="left", fontsize=10,
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_q3_alpha")


def main() -> None:
    fig_oos_distribution()
    fig_eps_target()
    fig_N_study()
    fig_alpha()


if __name__ == "__main__":
    main()
