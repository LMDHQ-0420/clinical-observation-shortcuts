"""Final PNAS main and supplementary panels, using only fig/*/plot_data.csv.gz."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from style import COLORS, FONT, figure, clean_axis, export, legend_figure
from primitives import (
    TASKS, TASK_LABELS, TASK_COLOR, MODELS, MODEL_LABELS, MODEL_COLOR,
    WINDOWS, WINDOW_COLOR, SETS, light, axes, bounds, violin, box, sina, zero, finish,
    draw_fig1a as old_concept,
)

ROOT = Path(__file__).resolve().parent
LABEL = dict(zip(TASKS, TASK_LABELS))
M_LABEL = dict(zip(MODELS, MODEL_LABELS))
AGES = ["<45", "45-64", "65-80", ">80"]
S3_CONDITIONS = (
    ("first_measurements", "clinical_state_treatment"),
    ("first_measurements", "full_model"),
    ("first_plus_latest", "clinical_state_treatment"),
    ("first_plus_latest", "full_model"),
)
SIZE = {
    "fig1a": (80, 74), "fig1b": (95, 74), "fig1c": (180, 72),
    "fig2a": (87.5, 88), "fig2b": (87.5, 88),
    "fig2c": (87.5, 88), "fig2d": (87.5, 88),
    "fig3a": (110, 80), "fig3b": (65, 80), "fig3c": (180, 72),
    "fig4a": (100, 105), "fig4b": (75, 105), "fig4c": (180, 71),
    "fig5a": (87.5, 90), "fig5b": (87.5, 90), "fig5c": (180, 86),
    "s1": (180, 90), "s2": (180, 90), "s3": (180, 72),
    "s4": (180, 85), "s5": (180, 180), "s6": (180, 72), "s7": (180, 72),
}
COMPOSITION = {
    "fig1": [["fig1a", "fig1b"], ["fig1c"]],
    "fig2": [["fig2a", "fig2b"], ["fig2c", "fig2d"]],
    "fig3": [["fig3a", "fig3b"], ["fig3c"]],
    "fig4": [["fig4a", "fig4b"], ["fig4c"]],
    "fig5": [["fig5a", "fig5b"], ["fig5c"]],
}
GAP = 5
VERTICAL_GAP = 4
CANVAS_MM = 180


def read(panel):
    return pd.read_csv(ROOT / panel / "plot_data.csv.gz")


def title(ax, task):
    label = LABEL[task]
    ax.set_title(label, loc="center", fontsize=FONT["category"], fontweight="normal", pad=2)


def supplementary_legend(fig, entries, glyph="box"):
    if glyph == "line":
        handles = [Line2D([], [], marker="o", color=color, lw=.8, markersize=2.4,
                          label=label) for label, color in entries]
    elif glyph == "point":
        handles = [Line2D([], [], marker="o", ls="", color=color, markersize=3,
                          label=label) for label, color in entries]
    else:
        handles = [Patch(facecolor=light(color, .36), edgecolor="none",
                         linewidth=0, label=label) for label, color in entries]
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(.985, .015),
               ncol=len(entries), frameon=False, borderaxespad=0,
               handletextpad=.35, columnspacing=1.1,
               handlelength=(.8 if glyph == "box" else 1.2),
               fontsize=FONT["legend"])


def tidy(ax):
    clean_axis(ax)
    ax.tick_params(pad=1.4)


def task_row(fig, rect, n=5, left=.10, bottom=.18, top=.96, wspace=.025):
    return axes(fig, rect, cols=n, left=left, right=.99, bottom=bottom,
                top=top, wspace=wspace)[0]


def task_column(fig, rect, left=.17, bottom=.10, top=.965, hspace=.070):
    return [row[0] for row in axes(fig, rect, rows=5, left=left, right=.98,
                                   bottom=bottom, top=top, hspace=hspace)]


def fig1a(fig, rect):
    old_concept(fig, rect)
    x, y, w, h = rect
    labels = ["ICU Death", "Hospital Death", "AKI", "Deterioration", "Escalation"]
    for i, label in enumerate(labels):
        fig.text(x + w * (.13 + i * .175), y + h * .035, label, ha="center", va="center",
                 fontsize=FONT["compact"], color=COLORS["ink"])


def fig1b(fig, rect):
    d = read("fig1b")
    ax = axes(fig, rect, left=.115, bottom=.21, top=.96)[0][0]
    allv = []
    for i, task in enumerate(TASKS):
        for j, (group, (_, color)) in enumerate(SETS.items()):
            v = d[(d.task == task) & (d.predictor_set == group)].auroc
            assert len(v) == 125
            violin(ax, i + (j - 1.5) * .19, v, color, width=.09)
            allv.extend(v)
    ax.set_xlim(-.53, 4.53)
    ax.set_ylim(*bounds(allv, pad=.06))
    ax.set_xticks(range(5), [LABEL[t] for t in TASKS],
                  rotation=29, ha="right")
    finish(ax, xlabel="Outcome", ylabel="AUROC")


def five_model_box(fig, rect, panel, value, ylabel, use_task_color=True):
    d = read(panel)
    axs = task_row(fig, rect, left=.07, bottom=10 / SIZE[panel][1], top=.96, wspace=.05)
    for ax, task in zip(axs, TASKS):
        sub = d[d.task == task]
        color = TASK_COLOR[task] if use_task_color else COLORS["teal"]
        for j, model in enumerate(MODELS):
            v = sub[sub.model == model][value]
            box(ax, j, v, color, width=.48)
            for k, win in enumerate(WINDOWS):
                vv = sub[(sub.model == model) & (sub.window_h == win)][value]
                if len(vv):
                    ax.plot(j + (k - 2) * .072, np.median(vv), "o", ms=2.5,
                            mfc=WINDOW_COLOR[win], mec="white", mew=.25, zorder=5)
        zero(ax)
        ax.set_xlim(-.48, 4.48)
        ax.set_ylim(*bounds(sub[value], zero=True, pad=.08))
        ax.set_xticks(range(5), MODEL_LABELS, rotation=33, ha="right")
        title(ax, task)
    axs[0].set_ylabel(ylabel, fontweight="bold")


def fig1c(fig, rect):
    five_model_box(fig, rect, "fig1c", "opg", "OPG")


def fig2a(fig, rect):
    d = read("fig2a")
    ax = axes(fig, rect, left=.44, bottom=.10, top=.965)[0][0]
    label = {"age": "Age", "gender": "Recorded Gender", "admission_source": "Admission Source",
             "hr_value": "Heart Rate", "rr_value": "Respiratory Rate",
             "sbp_value": "Systolic Blood Pressure", "dbp_value": "Diastolic Blood Pressure",
             "spo2_value": "Oxygen Saturation", "temp_value": "Temperature",
             "hr_observed": "Heart Rate Observed", "rr_observed": "Respiratory Rate Observed",
             "sbp_observed": "Systolic Blood Pressure Observed",
             "dbp_observed": "Diastolic Blood Pressure Observed",
             "spo2_observed": "Oxygen Saturation Observed",
             "temp_observed": "Temperature Observed"}
    names = sorted(d.covariate.unique(), key=lambda c: float(d[(d.covariate == c) &
                          (d.stage == "before")]["median"].iloc[0]))
    for i, cov in enumerate(names):
        for offset, stage, color in [(.17, "before", COLORS["blue"]),
                                     (-.17, "final", COLORS["orange"])]:
            q = d[(d.covariate == cov) & (d.stage == stage)].iloc[0]
            ax.barh(i + offset, q["median"], height=.27, color=light(color, .20),
                    edgecolor=color, linewidth=.45)
            ax.plot([q["min"], q["max"]], [i + offset] * 2, color=COLORS["ink"], lw=.5)
            for end in (q["min"], q["max"]):
                ax.plot(end, i + offset, "|", color=COLORS["ink"], ms=3)
    ax.axvline(.1, color=COLORS["gray_light"], lw=.7, ls=(0, (3, 2)))
    ax.set_xlim(0, d["max"].max() * 1.08)
    ax.set_yticks(range(len(names)), [label.get(c, c.replace("_", " ").title()
                         .replace("Observed", "Observed")) for c in names])
    finish(ax, xlabel="Absolute SMD", ylabel="Covariate")


def fig2b(fig, rect):
    d = read("fig2b")
    axs = task_column(fig, rect, left=.15, bottom=.10, top=.965)
    for i, (ax, task) in enumerate(zip(axs, TASKS)):
        sub = d[d.task == task]
        for j, win in enumerate(WINDOWS):
            ss = sub[sub.window_h == win]
            for off, col, color in [(-.17, "cpg", COLORS["orange"]),
                                    (.17, "opg", COLORS["teal"])]:
                v = ss[col].dropna()
                if len(v):
                    lo, med, hi = np.quantile(v, [.1, .5, .9])
                    ax.bar(j + off, med, width=.29, color=light(color, .24),
                           edgecolor=color, linewidth=.5)
                    ax.plot([j + off] * 2, [lo, hi], color=COLORS["ink"], lw=.6)
                    for end in (lo, hi):
                        ax.plot([j + off - .065, j + off + .065], [end, end],
                                color=COLORS["ink"], lw=.6)
        zero(ax)
        ax.set_xlim(-.5, 4.5)
        ax.set_ylim(*bounds(sub[["cpg", "opg"]].to_numpy(), zero=True))
        ax.set_xticks(range(5), [str(w) for w in WINDOWS] if i == 4 else [])
        title(ax, task)
    axs[2].set_ylabel("AUROC Gain", fontweight="bold")
    axs[-1].set_xlabel("Landmark Time (h)", fontweight="bold")


def fig2c(fig, rect):
    d = read("fig2c")
    axs = task_column(fig, rect, left=.15, bottom=.10, top=.965)
    for i, (ax, task) in enumerate(zip(axs, TASKS)):
        sub = d[d.task == task]
        for j, win in enumerate(WINDOWS):
            ss = sub[sub.window_h == win]
            violin(ax, j, ss.original_gain, COLORS["teal"], side="left", width=.27)
            violin(ax, j, ss.matched_gain, COLORS["orange"], side="right", width=.27)
        zero(ax)
        ax.set_xlim(-.5, 4.5)
        ax.set_ylim(*bounds(sub[["original_gain", "matched_gain"]].to_numpy(), zero=True))
        ax.set_xticks(range(5), [str(w) for w in WINDOWS] if i == 4 else [])
        title(ax, task)
    axs[2].set_ylabel("OPG", fontweight="bold")
    axs[-1].set_xlabel("Landmark Time (h)", fontweight="bold")


def fig2d(fig, rect):
    d = read("fig2d")
    axs = task_column(fig, rect, left=.19, bottom=.10, top=.965)
    for ax, task in zip(axs, TASKS):
        sub = d[d.task == task]
        for y, col, color in [(.26, "opg_before", COLORS["teal"]),
                              (.74, "opg_after", COLORS["orange"])]:
            box(ax, y, sub[col], color, vertical=False, width=.28)
            for k, model in enumerate(MODELS):
                v = sub[sub.model == model][col]
                ax.plot(v.mean(), y + (k - 2) * .047, "o", ms=2.6,
                        mfc=MODEL_COLOR[model], mec="white", mew=.2, zorder=5)
        zero(ax, "v")
        ax.set_xlim(*bounds(sub[["opg_before", "opg_after"]].to_numpy(),
                            zero=True))
        ax.set_ylim(-.04, 1.04)
        ax.set_yticks([.26, .74], ["Initial State", "Enhanced State"])
        title(ax, task)
    axs[-1].set_xlabel("OPG", fontweight="bold")


def fig3a(fig, rect):
    d = read("fig3a")
    ax = axes(fig, rect, left=.115, bottom=.20, top=.96)[0][0]
    for i, task in enumerate(TASKS):
        sub = d[d.task == task]
        violin(ax, i, sub.cpg, COLORS["coral"], side="left", width=.31)
        violin(ax, i, sub.opg, COLORS["blue"], side="right", width=.31)
    zero(ax)
    ax.set_xlim(-.5, 4.5)
    ax.set_ylim(*bounds(d[["cpg", "opg"]].to_numpy(), zero=True))
    ax.set_xticks(range(5), [LABEL[t] for t in TASKS],
                  rotation=28, ha="right")
    finish(ax, xlabel="Outcome", ylabel="AUROC Gain")


def fig3b(fig, rect):
    d = read("fig3b")
    ax = axes(fig, rect, left=.23, bottom=.12, top=.96)[0][0]
    for i, task in enumerate(TASKS):
        sina(ax, i, d[d.task == task].tpg, TASK_COLOR[task], span=.16)
    zero(ax, "v")
    ax.set_xlim(*bounds(d.tpg, zero=True))
    ax.set_ylim(-.52, 4.52)
    ax.set_yticks(range(5), [LABEL[t] for t in TASKS])
    finish(ax, xlabel="TPG")


def fig3c(fig, rect):
    five_model_box(fig, rect, "fig3c", "transfer_opg_change",
                   "OPG Transfer Change")


def fig4a(fig, rect):
    d = read("fig4a")
    axs = task_column(fig, rect, left=.13, bottom=.10, top=.965, hspace=.060)
    for i, (ax, task) in enumerate(zip(axs, TASKS)):
        sub = d[d.task == task]
        for j, age in enumerate(AGES):
            ss = sub[sub.age_group == age]
            violin(ax, j, ss[ss.environment == "internal"].opg,
                   COLORS["blue"], side="left", width=.30)
            violin(ax, j, ss[ss.environment == "external_pooled"].opg,
                   COLORS["coral"], side="right", width=.30)
        zero(ax)
        ax.set_xlim(-.45, 3.45)
        ax.set_ylim(*bounds(sub.opg, zero=True))
        ax.set_xticks(range(4), ["<45", "45–64", "65–80", ">80"] if i == 4 else [])
        title(ax, task)
    axs[2].set_ylabel("OPG", fontweight="bold")
    axs[-1].set_xlabel("Age Group", fontweight="bold")


def fig4b(fig, rect):
    d = read("fig4b")
    axs = task_column(fig, rect, left=.04, bottom=.10, top=.965, hspace=.060)
    for ax, task in zip(axs, TASKS):
        sub = d[d.task == task]
        violin(ax, .5, sub[sub.environment == "internal"].opg_age_gap,
               COLORS["blue"], orient="h", side="up", width=.35)
        violin(ax, .5, sub[sub.environment == "external_pooled"].opg_age_gap,
               COLORS["coral"], orient="h", side="down", width=.35)
        zero(ax, "v")
        ax.set_xlim(*bounds(sub.opg_age_gap, zero=True))
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        title(ax, task)
    axs[-1].set_xlabel("OPG Age Gap", fontweight="bold")


def fig4c(fig, rect):
    five_model_box(fig, rect, "fig4c", "opg_age_gap_change", "OPG Age Gap Change")


def fig5a(fig, rect):
    d = read("fig5a")
    ax = axes(fig, rect, left=.14, bottom=.175, top=.96)[0][0]
    for i, task in enumerate(TASKS):
        sub = d[d.task == task]
        violin(ax, i, sub[sub.environment == "internal"].brier_difference,
               COLORS["blue"], side="left", width=.32)
        violin(ax, i, sub[sub.environment == "external"].brier_difference,
               COLORS["coral"], side="right", width=.32)
    zero(ax)
    ax.set_xlim(-.5, 4.5)
    ax.set_ylim(*bounds(d.brier_difference, zero=True))
    ax.set_xticks(range(5), [LABEL[t] for t in TASKS],
                  rotation=30, ha="right")
    finish(ax, xlabel="Outcome", ylabel="Brier Score Difference")


def ridge(ax, y, values, color, height=.55):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 4:
        return
    lo, hi = bounds(v, pad=.08)
    hist, edge = np.histogram(v, bins=65, range=(lo, hi), density=True)
    kernel = np.array([1, 2, 4, 7, 10, 12, 10, 7, 4, 2, 1], float)
    den = np.convolve(hist, kernel / kernel.sum(), "same")
    xx = (edge[:-1] + edge[1:]) / 2
    yy = den / max(den.max(), 1e-12) * height
    ax.fill_between(xx, y, y + yy, color=light(color, .25), edgecolor="none")
    ax.plot(xx, y + yy, color=color, lw=.75)
    for q, c, lw in [(np.quantile(v, .25), COLORS["gray"], .6),
                      (np.quantile(v, .75), COLORS["gray"], .6),
                      (np.median(v), COLORS["ink"], 1.1)]:
        ax.plot([q, q], [y, y + np.interp(q, xx, yy)], color=c, lw=lw)


def fig5b(fig, rect):
    d = read("fig5b")
    ax = axes(fig, rect, left=.21, bottom=.11, top=.96)[0][0]
    h = d.groupby(["task", "hospital_id"], as_index=False).brier_difference.mean()
    for i, task in enumerate(TASKS):
        ridge(ax, i, h[h.task == task].brier_difference, TASK_COLOR[task], height=.58)
        for j, model in enumerate(MODELS):
            mean = d[(d.task == task) & (d.model == model)].brier_difference.mean()
            ax.plot(mean, i - .08 + (j - 2) * .055, "o", ms=2.5,
                    mfc=MODEL_COLOR[model], mec="white", mew=.2, zorder=5)
    zero(ax, "v")
    ax.set_xlim(*bounds(d.brier_difference, zero=True))
    ax.set_ylim(-.25, 4.75)
    ax.set_yticks(range(5), [LABEL[t] for t in TASKS])
    finish(ax, xlabel="Brier Score Difference")


def fig5c(fig, rect):
    d = read("fig5c")
    axs = task_row(fig, rect, left=.075, bottom=.10, top=.96, wspace=.05)
    for ax, task in zip(axs, TASKS):
        sub = d[d.task == task]
        for _, q in sub.iterrows():
            c = MODEL_COLOR[q.model]
            ax.errorbar(q.opg, q.brier_difference,
                        xerr=[[q.opg - q.opg_low],
                              [q.opg_high - q.opg]],
                        yerr=[[q.brier_difference - q.brier_difference_low],
                              [q.brier_difference_high - q.brier_difference]],
                        fmt="o", color=c, ecolor=c, markersize=3.2,
                        elinewidth=.65, capsize=1.5, capthick=.6, zorder=4)
        zero(ax)
        zero(ax, "v")
        ax.set_xlim(*bounds(sub[["opg_low", "opg_high"]].to_numpy(),
                            zero=True, pad=.12))
        ax.set_ylim(*bounds(sub[["brier_difference_low", "brier_difference_high"]].to_numpy(),
                            zero=True, pad=.12))
        title(ax, task)
    fig.text(rect[0] + rect[2] * .53, rect[1] + rect[3] * .015,
             "OPG", ha="center", fontsize=FONT["axis"], fontweight="bold")
    axs[0].set_ylabel("Brier Score Difference", fontweight="bold")


def context_or_diagnosis(fig, rect, panel, group, xlabel):
    d = read(panel)
    axs = task_row(fig, rect, left=.095 if panel == "s2" else .125,
                   bottom=.16, top=.96, wspace=.032)
    supplementary_legend(fig, [(LABEL[t], TASK_COLOR[t]) for t in TASKS])
    cats = sorted(d[group].dropna().unique(), key=str)
    category_labels = {0: "Other / Unclassified", 1: "Emergency",
                       2: "Transfer / Hospital", 3: "Elective / Procedure"}
    for ax, task in zip(axs, TASKS):
        sub = d[d.task == task]
        for i, cat in enumerate(cats):
            box(ax, i, sub[sub[group] == cat].opg, TASK_COLOR[task],
                vertical=False, width=.48)
        zero(ax, "v")
        ax.set_xlim(*bounds(sub.opg, zero=True))
        ax.set_ylim(-.5, len(cats) - .5)
        ax.set_yticks(range(len(cats)),
                      [category_labels.get(c, str(c).replace("_", " ").title()) for c in cats]
                      if task == TASKS[0] else [])
        title(ax, task)
        ax.set_xlabel(xlabel, fontweight="bold")


def s1(fig, rect):
    context_or_diagnosis(fig, rect, "s1", "admission_source", "OPG")


def s2(fig, rect):
    context_or_diagnosis(fig, rect, "s2", "diagnosis_stratum", "OPG")


def s3(fig, rect):
    d = read("s3")
    axs = task_row(fig, rect, left=.09, bottom=.20, top=.96, wspace=.05)
    supplementary_legend(fig, [(M_LABEL[m], MODEL_COLOR[m]) for m in MODELS])
    offsets = (-.29, -.11, .11, .29)
    for ax, task in zip(axs, TASKS):
        sub = d[d.task == task]
        for j, model in enumerate(MODELS):
            for offset, (state, predictor) in zip(offsets, S3_CONDITIONS):
                v = sub[(sub.model == model) & (sub.state_representation == state)
                        & (sub.predictor_set == predictor)].auroc
                if len(v):
                    box(ax, j + offset, v, MODEL_COLOR[model], width=.15)
        ax.set_xlim(-.55, 4.55)
        ax.set_ylim(*bounds(sub.auroc))
        ax.set_xticks(range(5), MODEL_LABELS, rotation=34, ha="right")
        title(ax, task)
    axs[0].set_ylabel("AUROC", fontweight="bold", labelpad=10)


def s4(fig, rect):
    d = read("s4")
    ax = axes(fig, rect, left=.09, bottom=.17, top=.96)[0][0]
    supplementary_legend(fig, [(LABEL[t], TASK_COLOR[t]) for t in TASKS])
    for i, task in enumerate(TASKS):
        ridge(ax, i, 100 * d[d.task == task].opg_reversal_rate, TASK_COLOR[task])
    ax.set_xlim(*bounds(100 * d.opg_reversal_rate, zero=True))
    ax.set_ylim(-.2, 4.75)
    ax.set_yticks(range(5), [LABEL[t] for t in TASKS])
    finish(ax, xlabel="OPG Reversal Rate (%)")


def s5(fig, rect):
    d = read("s5")
    grid = axes(fig, rect, cols=5, rows=5, left=.115, right=.98, bottom=.06,
                top=.97, wspace=.025, hspace=.025)
    supplementary_legend(fig, [("Clinical State And Treatment", COLORS["rose"]),
                               ("Full Model", COLORS["teal"])], glyph="line")
    for i, task in enumerate(TASKS):
        for j, model in enumerate(MODELS):
            ax = grid[i][j]
            sub = d[(d.task == task) & (d.model == model)]
            ax.plot([0, 1], [0, 1], ls=(0, (3, 2)), lw=.65, color=COLORS["gray_light"])
            for group, color in [("clinical_state_treatment", COLORS["rose"]),
                                 ("full_model", COLORS["teal"])]:
                ss = sub[sub.predictor_set == group].sort_values("bin_index")
                ax.plot(ss.predicted_risk, ss.observed_risk, "-o", color=color,
                        lw=.8, ms=1.8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            if i == 0:
                ax.set_title(M_LABEL[model], fontsize=FONT["category"], pad=2)
            if j == 0:
                ax.set_ylabel(LABEL[task],
                              fontsize=FONT["category"], labelpad=9)
            if i < 4:
                ax.set_xticklabels([])
            if j > 0:
                ax.set_yticklabels([])
    fig.text(rect[0] + rect[2] * .54, rect[1] + rect[3] * .015,
             "Predicted Risk", ha="center", fontsize=FONT["axis"], fontweight="bold")
    fig.text(rect[0] + rect[2] * .015, rect[1] + rect[3] * .5,
             "Observed Event Rate", va="center", rotation=90,
             fontsize=FONT["axis"], fontweight="bold")


def s6(fig, rect):
    d = read("s6")
    axs = task_row(fig, rect, left=.095, bottom=.20, top=.96, wspace=.05)
    supplementary_legend(fig, [(M_LABEL[m], MODEL_COLOR[m]) for m in MODELS])
    for ax, task in zip(axs, TASKS):
        sub = d[d.task == task]
        for j, model in enumerate(MODELS):
            box(ax, j, sub[sub.model == model].brier_difference,
                MODEL_COLOR[model], width=.48)
        zero(ax)
        ax.set_xlim(-.48, 4.48)
        ax.set_ylim(*bounds(sub.brier_difference, zero=True))
        ax.set_xticks(range(5), MODEL_LABELS, rotation=34, ha="right")
        title(ax, task)
    axs[0].set_ylabel("Brier Score Difference", fontweight="bold", labelpad=10)


def s7(fig, rect):
    d = read("s7")
    axs = task_row(fig, rect, left=.08, bottom=.20, top=.96, wspace=.05)
    supplementary_legend(fig, [(str(w) + " h", WINDOW_COLOR[w]) for w in WINDOWS],
                         glyph="point")
    for ax, task in zip(axs, TASKS):
        sub = d[d.task == task]
        per = sub.groupby(["model", "hospital_id"], as_index=False).opg_age_gap_change.mean()
        for j, model in enumerate(MODELS):
            box(ax, j, per[per.model == model].opg_age_gap_change,
                TASK_COLOR[task], width=.48)
            for k, win in enumerate(WINDOWS):
                v = sub[(sub.model == model) & (sub.window_h == win)].opg_age_gap_change
                if len(v):
                    ax.plot(j + (k - 2) * .072, np.median(v), "o", ms=2.5,
                            mfc=WINDOW_COLOR[win], mec="white", mew=.2)
        zero(ax)
        ax.set_xlim(-.48, 4.48)
        ax.set_ylim(*bounds(sub.opg_age_gap_change, zero=True))
        ax.set_xticks(range(5), MODEL_LABELS, rotation=34, ha="right")
        title(ax, task)
    axs[0].set_ylabel("OPG Age Gap Change", fontweight="bold", labelpad=10)


DRAW = {name: globals()[name] for name in SIZE}
# Each entry is (filename suffix, plotted mark, labelled colours).
# A blank suffix keeps the established <panel>-legend filename.
LEGENDS = {
    "fig1b": [("", "violin", [(v[0], v[1]) for v in SETS.values()])],
    "fig1c": [("", "point", [(str(w) + " h", WINDOW_COLOR[w]) for w in WINDOWS])],
    "fig2a": [("", "bar", [("Before Matching", COLORS["blue"]),
                             ("After Matching", COLORS["orange"])])],
    "fig2b": [("", "bar", [("CPG", COLORS["orange"]), ("OPG", COLORS["teal"])])],
    "fig2c": [("", "violin", [("Original Cohort", COLORS["teal"]),
                                ("Matched Cohort", COLORS["orange"])])],
    "fig2d": [("condition", "box", [("Initial State", COLORS["teal"]),
                                     ("Enhanced State", COLORS["orange"])]),
              ("model", "point", [(M_LABEL[m], MODEL_COLOR[m]) for m in MODELS])],
    "fig3a": [("", "violin", [("CPG", COLORS["coral"]), ("OPG", COLORS["blue"])])],
    "fig3b": [("", "point", [(LABEL[t], TASK_COLOR[t]) for t in TASKS])],
    "fig3c": [("", "point", [(str(w) + " h", WINDOW_COLOR[w]) for w in WINDOWS])],
    "fig4a": [("", "violin", [("MIMIC-IV (Internal)", COLORS["blue"]),
                                ("eICU-CRD (External)", COLORS["coral"])])],
    "fig4b": [("", "violin", [("MIMIC-IV (Internal)", COLORS["blue"]),
                                ("eICU-CRD (External)", COLORS["coral"])])],
    "fig4c": [("", "point", [(str(w) + " h", WINDOW_COLOR[w]) for w in WINDOWS])],
    "fig5a": [("", "violin", [("MIMIC-IV (Internal)", COLORS["blue"]),
                                ("eICU-CRD (External)", COLORS["coral"])])],
    "fig5b": [("", "point", [(M_LABEL[m], MODEL_COLOR[m]) for m in MODELS])],
    "fig5c": [("", "point", [(M_LABEL[m], MODEL_COLOR[m]) for m in MODELS])],
}


def legend_stem(panel, suffix):
    return panel + "-legend" + ("-" + suffix if suffix else "")


def legend_handles(mark, entries):
    if mark == "point":
        return [Line2D([], [], marker="o", ls="", color=color, markersize=3,
                       label=label) for label, color in entries]
    if mark not in {"violin", "bar", "box"}:
        raise ValueError(f"Unsupported legend mark: {mark}")
    shade = {"violin": .22, "bar": .22, "box": .36}[mark]
    return [Patch(facecolor=light(color, shade), edgecolor="none",
                  linewidth=0, label=label) for label, color in entries]


def render_legends(name):
    for suffix, mark, entries in LEGENDS.get(name, []):
        handles = legend_handles(mark, entries)
        spacing = ({"handlelength": 0, "handletextpad": .3,
                    "columnspacing": .55} if name == "fig3b" else {})
        legend_canvas = legend_figure(handles, 180, 8, len(handles), **spacing)
        export(legend_canvas, ROOT / name, legend_stem(name, suffix))


def render_panel(name):
    w, h = SIZE[name]
    canvas = figure(w, h)
    DRAW[name](canvas, (0, 0, 1, 1))
    export(canvas, ROOT / name, name)
    render_legends(name)
