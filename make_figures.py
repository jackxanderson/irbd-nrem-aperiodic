"""
Figures for "Abnormalities in aperiodic and spindle activity during non-REM
sleep in isolated REM sleep behaviour disorder".

Usage:   python make_figures.py
Input:   data/iRBD_dataset_deidentified.xlsx (from Zenodo) and figure_data/
Output:  results/Figure_1.png, Figure_2.png and Figure_S1.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_curve

import run_statistics as rs

HC, IRBD = "#4A7AB8", "#A93C2E"
HYPOSMIA, ANOSMIA = "#2E8673", "#BE8F2E"
SLOW, FAST = "#8FA5D3", "#DD8452"
HIGH, LOW = "#21679C", "#C0332B"
NAVY = "#1F3864"
FEATURES = {"aperiodic": ("Aperiodic", "#2F4B72"), "density": ("Spindle density", "#C8AE2B"),
            "coupling": ("Coupling", "#713C97")}
FREQ = np.geomspace(1, 30, 100)

# Fitted aperiodic line of the representative participant in Figure 1a
EXAMPLE_INTERCEPT, EXAMPLE_SLOPE = 4.68, -2.00

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"],
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def panel_letter(fig, x, y, letter):
    fig.text(x, y, letter, fontsize=20, fontweight="bold", va="top")


def log_frequency_axis(ax, ticks=(1, 3, 10, 30)):
    ax.set_xscale("log")
    ax.set_xticks(ticks, ticks)
    ax.minorticks_off()
    ax.set_xlabel("Frequency (Hz, log scale)")


def p_text(ax, x, y, text, p):
    ax.text(x, y, text, transform=ax.transAxes, style="italic", color="dimgrey",
            weight="bold" if p < 0.05 else "normal")


def aperiodic_fits(ax, df, ch, groups, colours, table):
    """Individual and group-mean fitted aperiodic lines at one electrode."""
    label, *names = groups
    for name, colour in zip(names, colours):
        d = df.loc[df[label] == name, [f"{ch}_aperiodic_intercept", f"{ch}_aperiodic_slope"]].dropna()
        for intercept, slope in d.to_numpy():
            ax.plot(FREQ, intercept + slope * np.log(FREQ), color=colour, alpha=0.12, lw=0.6)
        intercept, slope = d.mean()
        ax.plot(FREQ, intercept + slope * np.log(FREQ), color=colour, lw=3, label=name, zorder=3)
        ax.plot(1, intercept, "o", color=colour, ms=7, zorder=4)
    log_frequency_axis(ax)
    ax.set(title=ch, ylim=(-8.5, 8))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.13), frameon=False, fontsize=9)
    p = table.set_index("Measure")["pFDR"]
    for y, par in ((0.08, "slope"), (0.02, "intercept")):
        p_text(ax, 0.04, y, f"{par.capitalize()} p = {rs.fmt_p(p[f'{ch} {par}'])}", p[f"{ch} {par}"])


def raincloud(ax, df, column, groups, colours, p=None):
    """Points, box plot and density for two groups."""
    label, *names = groups
    rng = np.random.default_rng(rs.SEED)
    for i, (name, colour) in enumerate(zip(names, colours)):
        v = df.loc[df[label] == name, column].dropna().to_numpy()
        ax.plot(i - 0.22 + rng.uniform(-0.06, 0.06, len(v)), v, "o", color="grey", ms=3, alpha=0.6, mew=0)
        ax.boxplot(v, positions=[i], widths=0.16, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": colour}, medianprops={"color": "black"})
        grid = np.linspace(v.min(), v.max(), 200)
        density = gaussian_kde(v)(grid)
        ax.fill_betweenx(grid, i + 0.12, i + 0.12 + 0.4 * density / density.max(), color=colour, alpha=0.5, lw=0)
    ax.set_xticks([0, 1], [n.replace("Hyposmia/Normosmia", "Hypo+\nNormosmia") for n in names])
    ax.set(xlim=(-0.4, 1.6), ylim=(-0.1, 4.7), title=column.replace("_density", "").replace("_", " "))
    ax.set_ylabel("Spindle density (per min)")
    if p is not None:
        p_text(ax, 0.5, 0.94, f"p = {rs.fmt_p(p)}", p)


# ------------------------------------------------------------------- Figure 1
def figure_1(df):
    fig = plt.figure(figsize=(15, 8.5))

    # a: aperiodic parameterisation in a representative participant
    s = pd.read_csv("figure_data/fig1a_spectrum.csv")
    ax = fig.add_axes([0.05, 0.55, 0.14, 0.37])
    ax.plot(s.frequency_hz, s.total_db, color=HC, alpha=0.6)
    ax.plot(s.frequency_hz, s.aperiodic_db, "--", color=HC, lw=2.2)
    ax.fill_between(s.frequency_hz, s.total_db, s.aperiodic_db, color=HC, alpha=0.14)
    for start, end, band in ((1, 4, "δ"), (4, 8, "θ"), (8, 12, "α"), (12, 16, "σ"), (16, 30, "β")):
        ax.text((start + end) / 2, 17.5, band, ha="center", fontsize=13, color="dimgrey")
        if start > 1:
            ax.axvline(start, color="lightgrey", ls=":", lw=1)
    ax.set(xlabel="Frequency (Hz)", ylabel="Power (dB; 10·log₁₀ µV²/Hz)", xticks=(4, 8, 12, 16, 20, 25, 30))

    ax = fig.add_axes([0.235, 0.55, 0.12, 0.37])
    ax.plot(FREQ, EXAMPLE_INTERCEPT + EXAMPLE_SLOPE * np.log(FREQ), "--", color=HC, lw=2.5)
    ax.plot(1, EXAMPLE_INTERCEPT, "o", color=HC, ms=8)
    arrow = {"arrowstyle": "-|>", "color": "black"}
    ax.annotate("Aperiodic\nintercept", (1.15, EXAMPLE_INTERCEPT), (3, 4.6), arrowprops=arrow, weight="bold", va="center")
    ax.annotate("Aperiodic slope", (4.3, 1.6), (1.15, -0.8), arrowprops=arrow, weight="bold")
    log_frequency_axis(ax, (1, 2, 4, 8, 16, 30))
    ax.set_ylabel("Aperiodic power (ln µV²/Hz)")

    # b: group comparison of aperiodic fits
    table = rs.compare(df, rs.APERIODIC)
    for i, ch in enumerate(("F3", "C3", "O1")):
        ax = fig.add_axes([0.40 + 0.115 * i, 0.55, 0.10, 0.37])
        aperiodic_fits(ax, df, ch, rs.GROUPS, (HC, IRBD), table)
        if i == 0:
            ax.set_ylabel("Aperiodic power (ln µV²/Hz)")
        else:
            ax.set_yticklabels([])

    # c: spindle density
    p = rs.compare(df, rs.DENSITY).set_index("Measure")["pFDR"]
    for i, (ch, sp) in enumerate((("F3", "fast"), ("F3", "slow"), ("C3", "fast"), ("C3", "slow"))):
        ax = fig.add_axes([0.05 + 0.175 * i, 0.08, 0.14, 0.34])
        raincloud(ax, df, f"{ch}_{sp}_density", rs.GROUPS, (HC, IRBD), p[f"{ch} {sp}"])

    # d: phase of the slow oscillation at C3 spindles
    hist = pd.read_csv("figure_data/fig1d_phase_histogram.csv")
    for group, y in (("HC", 0.55), ("iRBD", 0.08)):
        h = hist[hist.group == group]
        ax = fig.add_axes([0.80, y + 0.20, 0.18, 0.17])
        ax.bar(h.phase_deg, h.slow_spindles, 19, color=SLOW, alpha=0.8)
        ax.bar(h.phase_deg, h.fast_spindles, 19, color=FAST, alpha=0.75)
        ax.plot(h.phase_deg, h.mean_slow_oscillation, color="#5C2321", lw=2)
        ax.set(title=f"{group} (C3)", ylabel="Coupled spindles (n)", xlabel="SO phase", xlim=(0, 360), ylim=(0, 490))
        ax.set_xticks(range(0, 361, 90), [f"{t}°" for t in range(0, 361, 90)])

        ax = fig.add_axes([0.85, y - 0.035, 0.08, 0.13], projection="polar", theta_offset=np.pi / 2, theta_direction=-1)
        bins = np.linspace(0, 2 * np.pi, 19)
        for sp, colour in (("slow", SLOW), ("fast", FAST)):
            angle = np.deg2rad(df.loc[df.Group == group, f"C3_{sp}_coupl_angle_deg"].dropna())
            n = np.histogram(angle, bins)[0]
            ax.bar(bins[:-1], n / n.max(), np.diff(bins), align="edge", color=colour, alpha=0.6)
        ax.set_xticks(np.arange(4) * np.pi / 2, ["0", "π/2", "π", "3π/2"])
        ax.set_yticks([0.5, 1], [])
    fig.legend(handles=[Patch(color=SLOW, label="Slow"), Patch(color=FAST, label="Fast")],
               loc="lower left", bbox_to_anchor=(0.755, 0.01), frameon=False, title="Spindle type")

    for x, y, letter in ((0.01, 0.98, "a"), (0.365, 0.98, "b"), (0.01, 0.48, "c"), (0.755, 0.98, "d")):
        panel_letter(fig, x, y, letter)
    return fig


# ------------------------------------------------------------------- Figure 2
def figure_2(df):
    irbd = df[df["Group"] == "iRBD"]
    fig = plt.figure(figsize=(15, 8.5))

    # a: aperiodic fits by olfactory status
    table = rs.compare(irbd, rs.APERIODIC, groups=rs.OLFACTORY)
    for i, ch in enumerate(("F3", "C3", "O1")):
        ax = fig.add_axes([0.05 + 0.155 * i, 0.52, 0.135, 0.40])
        aperiodic_fits(ax, irbd, ch, rs.OLFACTORY, (HYPOSMIA, ANOSMIA), table)
        if i == 0:
            ax.set_ylabel("Aperiodic power (ln µV²/Hz)")
        else:
            ax.set_yticklabels([])

    # b: spindle density by olfactory status
    for i, (ch, sp) in enumerate((("F3", "fast"), ("F3", "slow"), ("C3", "fast"), ("C3", "slow"))):
        ax = fig.add_axes([0.05 + 0.12 * i, 0.08, 0.09, 0.30])
        raincloud(ax, irbd, f"{ch}_{sp}_density", rs.OLFACTORY, (HYPOSMIA, ANOSMIA))
        if i:
            ax.set_ylabel("")

    # c: conversion-free survival by C3 intercept (median split)
    ax = fig.add_axes([0.60, 0.38, 0.38, 0.52])
    d = rs.median_split(irbd, "C3_aperiodic_intercept")
    years = range(0, 9, 2)
    for high, name, colour, y in ((True, "High", HIGH, 0.22), (False, "Low", LOW, 0.17)):
        g = d[d["High"] == high]
        km = KaplanMeierFitter().fit(g["followup_years"], g["Converter"])
        km.plot_survival_function(ax=ax, ci_show=False, color=colour, lw=3, label=f"{name} C3 intercept (n={len(g)})")
        for t in years:
            fig.text(0.60 + 0.38 * t / 8.5, y, int((g["followup_years"] >= t).sum()), color=colour, ha="center", weight="bold")
    fig.text(0.60, 0.27, "At risk", weight="bold", ha="center")
    cox = rs.cox_models(irbd).set_index("Measure").loc["C3 aperiodic intercept"]
    ax.text(0.98, 0.95, f"HR = {cox['HR']:.2f} [{cox['CI low']:.2f}-{cox['CI high']:.2f}]\np = {rs.fmt_p(cox['p'])}",
            transform=ax.transAxes, ha="right", va="top", bbox={"fc": "white", "ec": "lightgrey"})
    ax.set(xlim=(0, 8.5), ylim=(-0.02, 1.02), xticks=years, xlabel="Time from PSG (years)", ylabel="Conversion-free survival",
           title="C3 NREM aperiodic intercept and phenoconversion to LBD")
    ax.legend(loc="lower left")

    for x, y, letter in ((0.01, 0.98, "a"), (0.01, 0.45, "b"), (0.55, 0.98, "c")):
        panel_letter(fig, x, y, letter)
    return fig


# ------------------------------------------------------------------ Figure S1
def feature_bars(ax, values):
    colours = [next(c for k, (_, c) in FEATURES.items() if k in name) for name in values.index]
    ax.barh(values.index, values, color=colours)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)


def figure_s1(df):
    ml = rs.classification(df)
    fig = plt.figure(figsize=(15, 8.5))

    ax = fig.add_axes([0.16, 0.50, 0.42, 0.43])
    feature_bars(ax, ml["importance"])
    ax.bar_label(ax.containers[0], fmt="%.3f", padding=3, fontsize=9)
    ax.set(title="Random forest", xlabel="Feature importance (mean decrease in impurity)")
    ax.legend(handles=[Patch(color=c, label=n) for n, c in FEATURES.values()], loc="lower right")

    ax = fig.add_axes([0.68, 0.50, 0.28, 0.43])
    fpr, tpr, _ = roc_curve(ml["y"], ml["forest_prob"])
    ax.plot(fpr, tpr, color=HC, lw=2.5)
    ax.fill_between(fpr, tpr, alpha=0.1, color=HC)
    ax.add_line(Line2D([0, 1], [0, 1], color="grey", ls="--"))
    ax.text(0.97, 0.05, f"AUC = {ml['forest_auc']:.3f}\nOOB accuracy = {ml['oob']:.3f}", ha="right", bbox={"fc": "white", "ec": "lightgrey"})
    ax.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))

    ax = fig.add_axes([0.25, 0.08, 0.55, 0.28])
    feature_bars(ax, ml["lasso_coef"])
    ax.axvline(0, color="black", lw=0.8)
    ax.text(0.02, 0.06, f"AUC = {ml['lasso_auc']:.3f}", transform=ax.transAxes, bbox={"fc": "white", "ec": "lightgrey"})
    ax.set(title="LASSO", xlabel="LASSO coefficient (standardised)")

    for x, y, letter in ((0.02, 0.98, "a"), (0.63, 0.98, "b"), (0.10, 0.42, "c")):
        panel_letter(fig, x, y, letter)
    return fig


if __name__ == "__main__":
    rs.RESULTS.mkdir(exist_ok=True)
    data = rs.load_data()
    for name, draw in (("Figure_1", figure_1), ("Figure_2", figure_2), ("Figure_S1", figure_s1)):
        draw(data).savefig(rs.RESULTS / f"{name}.png", dpi=300)
        print(f"Saved {rs.RESULTS / name}.png")
