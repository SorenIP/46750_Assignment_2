"""Plot saved Q3 stochastic-pricing runs.

Run ``python -m src.q3_plot_sdp`` to create in-sample comparison figures for every
scenario set and OOS figures for each available trained-model/OOS-set pair.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from src.q3_sdp import DP_BASE_PRICES, OUT

PANELS = [
    ("community_cost_DKK", "Community cost [DKK]"),
    ("budget_DKK", "Budget: payments − meter bill [DKK]"),
    ("exceedance_kWh", "Cap exceedance [Wh]"),
    ("IR_shortfall_total_DKK", "Total IR shortfall [DKK]"),
]
INK, GRID, SURFACE = "#171717", "#e4e3df", "#ffffff"
SCENARIO_SETS = ("IS_N10_cv", "IS_N10", "IS_N5", "expected")


def _label(row: pd.Series) -> str:
    if "objective" not in row or pd.isna(row.get("objective")):
        return str(row.get("model", "SDP run"))
    objective = str(row.get("objective", "E"))
    if objective == "CVaR":
        label = f"CVaR γ={row.get('gamma', 0.5):g}, α={row.get('cvar_alpha', 0.95):g}"
    else:
        label = "E"
    requirements = {"expected": "E[BB,IR]", "every_scenario": "all BB/IR", "chance": "chance BB/IR"}
    req = str(row.get("requirements", "expected"))
    cap_mode = {"penalty_only": "penalty", "every_scenario": "hard", "chance": "chance"}
    cap = str(row.get("cap_mode", "penalty_only"))
    label += f" | req: {requirements.get(req, req)}"
    if req == "chance" or cap == "chance":
        label += f", ε={row.get('epsilon', 0.1):g}"
    if cap != "penalty_only":
        label += f" | cap: {cap_mode.get(cap, cap)}"
    regularized = row.get("price_regularized", False)
    if isinstance(regularized, str):
        regularized = regularized.strip().lower() in {"true", "1"}
    if pd.notna(regularized) and bool(regularized):
        label += " | C-dual price regularization"
    return label


def _scenario_set(model: str) -> str:
    for set_name in SCENARIO_SETS:
        if model.endswith(f"_{set_name}"):
            return set_name
    return "unknown"


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    order = np.argsort(values)
    vals, probs = values[order], weights[order]
    centers = (np.cumsum(probs) - 0.5 * probs) / probs.sum()
    return tuple(float(np.interp(q, centers, vals)) for q in (0.05, 0.5, 0.95))


def _price_distance(run: dict, reference: pd.Series | None) -> float:
    saved = run["summary"].get("price_deviation_sum_DKK_per_kWh", np.nan)
    if pd.notna(saved):
        return float(saved)
    path = OUT / f"{run['model']}_prices.csv"
    if reference is None or not path.exists():
        return np.nan
    prices = pd.read_csv(path, index_col="hour").reindex(range(24))
    return float(prices.sub(reference, axis=0).abs().to_numpy().sum())


def _plot_group(runs: list[dict], title: str, output_stem: str,
                reference: pd.Series | None) -> None:
    n = len(runs)
    fig, axes = plt.subplots(2, 3, figsize=(18, max(7.0, 0.7 * n + 4.0)))
    rng = np.random.default_rng(0)
    y_positions = np.arange(n)[::-1]
    colors = plt.get_cmap("tab10").colors
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#52514e", "axes.labelcolor": INK,
                         "xtick.color": "#52514e", "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})

    for i, (column, axis_label) in enumerate(PANELS):
        ax = axes.flat[i]
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-3, 3))
        formatter.set_useOffset(False)
        ax.xaxis.set_major_formatter(formatter)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        if column == "budget_DKK":
            ax.axvline(0, color="#52514e", linewidth=0.8)
        for y, run, color in zip(y_positions, runs, colors):
            data = run["data"]
            values = data[column].to_numpy(dtype=float)
            if column == "exceedance_kWh":
                values = values * 1000.0
                values[np.abs(values) < 1e-6] = 0.0
            elif column in {"budget_DKK", "IR_shortfall_total_DKK"}:
                values[np.abs(values) < 1e-8] = 0.0
            weights = (data["probability"].to_numpy(dtype=float) if "probability" in data
                       else np.ones(len(values), dtype=float))
            weights = weights / weights.sum()
            q05, q50, q95 = _weighted_quantiles(values, weights)
            mean = float(np.average(values, weights=weights))
            ax.add_patch(plt.Rectangle((q05, y - 0.22), q95 - q05, 0.44, facecolor=color,
                                       alpha=0.16, edgecolor=color, linewidth=0.8))
            ax.plot([q50, q50], [y - 0.22, y + 0.22], color=color, linewidth=1.8)
            ax.scatter(values, y + rng.uniform(-0.13, 0.13, len(values)), s=15, color=color,
                       alpha=0.65, edgecolor=SURFACE, linewidth=0.35, zorder=3)
            ax.scatter([mean], [y], marker="D", s=27, color=INK, edgecolor=SURFACE,
                       linewidth=0.7, zorder=4)
        ax.set_xlabel(axis_label)
        ax.tick_params(axis="y", length=0)

    objective_ax = axes[1, 1]
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-3, 3))
    formatter.set_useOffset(False)
    objective_ax.xaxis.set_major_formatter(formatter)
    objective_ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    objective_ax.grid(axis="x", color=GRID, linewidth=0.6)
    objective_ax.set_axisbelow(True)
    objective_ax.set_xlabel("Objective / expected cost [DKK]")
    for y, run, color in zip(y_positions, runs, colors):
        summary = run["summary"]
        expected = summary.get("in_sample_expected_cost_DKK", np.nan)
        objective = summary.get("objective_value_DKK", np.nan)
        if pd.isna(expected):
            data = run["data"]
            weights = (data["probability"].to_numpy(dtype=float) if "probability" in data
                       else np.ones(len(data), dtype=float))
            expected = float(np.average(data["community_cost_DKK"].to_numpy(dtype=float), weights=weights))
        if pd.notna(expected):
            objective_ax.scatter([float(expected)], [y - 0.10], marker="D", s=28, color=color,
                                 edgecolor=SURFACE, linewidth=0.7, zorder=3)
        if pd.notna(objective):
            objective_ax.scatter([float(objective)], [y + 0.10], marker="o", s=28, color=INK,
                                 edgecolor=SURFACE, linewidth=0.7, zorder=4)

    distance_ax = axes[1, 2]
    distance_ax.grid(axis="x", color=GRID, linewidth=0.6)
    distance_ax.set_axisbelow(True)
    distance_ax.set_xlabel("Sum of |price − C-dual price| [DKK/kWh]")
    distance_ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    for y, run, color in zip(y_positions, runs, colors):
        distance = _price_distance(run, reference)
        if np.isfinite(distance):
            distance_ax.scatter([distance], [y], marker="D", s=30, color=color,
                                edgecolor=SURFACE, linewidth=0.7, zorder=3)

    labels = [run["label"] for run in runs]
    axes[0, 0].set_yticks(y_positions, labels)
    axes[1, 0].set_yticks(y_positions, labels)
    for ax in (axes[0, 1], axes[0, 2], axes[1, 1], axes[1, 2]):
        ax.set_yticks(y_positions, [""] * n)
    for ax in axes.flat:
        ax.set_ylim(-0.55, n - 0.45)
        ax.tick_params(axis="y", length=0)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#777777", alpha=0.16, edgecolor="#777777",
                      label="weighted q05–q95; line = median"),
        plt.Line2D([], [], marker="o", linestyle="", color="#777777", markersize=4,
                   label="scenario"),
        plt.Line2D([], [], marker="D", linestyle="", color=INK, markersize=4,
                   label="scenario-weighted mean"),
        plt.Line2D([], [], marker="D", linestyle="", color="#777777", markersize=4,
                   label="expected cost"),
        plt.Line2D([], [], marker="o", linestyle="", color=INK, markersize=4,
                   label="optimization objective"),
        plt.Line2D([], [], marker="D", linestyle="", color="#777777", markersize=4,
                   label="price distance from C dual"),
    ]
    fig.suptitle(title, y=0.99, fontsize=11, color=INK)
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.95))
    fig.subplots_adjust(left=0.25, right=0.99, bottom=0.08, top=0.88, wspace=0.38, hspace=0.48)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{output_stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT / (output_stem + '.pdf')} (+ .png)")


def main() -> None:
    summary_path = OUT / "SDP_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} not found: run src.q3_sdp first")
    summary = pd.read_csv(summary_path)
    by_model = {str(row["model"]): row for _, row in summary.iterrows()}
    reference = None
    if DP_BASE_PRICES.exists():
        frame = pd.read_csv(DP_BASE_PRICES, index_col="hour")
        if "posted_price" in frame:
            reference = frame["posted_price"].reindex(range(24))
    if reference is None or not np.isfinite(reference.to_numpy(dtype=float)).all():
        print(f"warning: C-dual reference unavailable from {DP_BASE_PRICES}; price-distance panel will be blank")
        reference = None

    in_sample_groups: dict[str, list[dict]] = {}
    for path in sorted(OUT.glob("SDP_*_in_sample.csv")):
        model = path.name.removesuffix("_in_sample.csv")
        row = by_model.get(model)
        if row is None:
            print(f"{path.name}: summary row missing; plotting scenario metrics from the run file")
            row = pd.Series({"model": model, "set": _scenario_set(model)})
        data = pd.read_csv(path)
        required = {column for column, _ in PANELS}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"{path.name} is missing plot columns: {sorted(missing)}")
        run = {"model": model, "summary": row, "data": data, "label": _label(row)}
        in_sample_groups.setdefault(str(row["set"]), []).append(run)

    if not in_sample_groups:
        raise FileNotFoundError(f"no matching SDP_*_in_sample.csv files in {OUT}")
    for set_name, runs in sorted(in_sample_groups.items()):
        _plot_group(runs, f"SDP variants: in-sample outcomes ({set_name})",
                    f"SDP_variants_{set_name}_in_sample", reference)

    oos_groups: dict[tuple[str, str], list[dict]] = {}
    for model, row in by_model.items():
        for path in sorted(OUT.glob(f"{model}_on_*.csv")):
            if path.stem.endswith("_members"):
                continue
            oos_set = path.stem.removeprefix(f"{model}_on_")
            data = pd.read_csv(path)
            required = {column for column, _ in PANELS}
            missing = required - set(data.columns)
            if missing:
                raise ValueError(f"{path.name} is missing plot columns: {sorted(missing)}")
            run = {"model": model, "summary": row, "data": data, "label": _label(row)}
            oos_groups.setdefault((str(row["set"]), oos_set), []).append(run)
    for (train_set, oos_set), runs in sorted(oos_groups.items()):
        _plot_group(runs, f"SDP variants: out-of-sample outcomes ({train_set} → {oos_set})",
                    f"SDP_variants_{train_set}_on_{oos_set}", reference)


if __name__ == "__main__":
    main()
