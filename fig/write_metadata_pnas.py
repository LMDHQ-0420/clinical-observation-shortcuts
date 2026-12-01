#!/usr/bin/env python3
"""Write figure specifications from the user-confirmed PNAS panel plan."""
from pathlib import Path
import yaml
from panels import SIZE, COMPOSITION, GAP, VERTICAL_GAP, CANVAS_MM

ROOT = Path(__file__).resolve().parent
SOURCE = {
    "fig1a": [], "fig1b": ["exp1/model_metrics.csv.gz"],
    "fig1c": ["exp1/model_metrics.csv.gz", "exp1/gain_metrics.csv.gz"],
    "fig2a": ["exp2/matched_task_balance.csv.gz", "exp2/matched_task_balance_covariates.csv.gz"],
    "fig2b": ["exp2/matched_metrics.csv.gz", "exp2/matched_contrasts.csv.gz"],
    "fig2c": ["exp1/model_metrics.csv.gz", "exp2/matched_metrics.csv.gz", "exp2/matched_contrasts.csv.gz"],
    "fig2d": ["exp2/state_control_metrics.csv.gz", "exp2/state_control_contrasts.csv.gz"],
    "fig3a": ["exp1/model_metrics.csv.gz", "exp3/gain_components.csv.gz"],
    "fig3b": ["exp1/model_metrics.csv.gz", "exp3/gain_components.csv.gz"],
    "fig3c": ["exp3/transfer_components.csv.gz"],
    "fig4a": ["exp4/age_metrics.csv.gz"], "fig4b": ["exp4/age_contrasts.csv.gz"],
    "fig4c": ["exp4/age_transfer_contrasts.csv.gz"],
    "fig5a": ["exp5/probability_contrasts.csv.gz", "exp5/calibration_maps.csv.gz"],
    "fig5b": ["exp5/probability_contrasts.csv.gz", "exp5/calibration_maps.csv.gz"],
    "fig5c": ["exp5/probability_contrasts.csv.gz", "exp5/calibration_maps.csv.gz"],
    "s1": ["exp2/context_metrics.csv.gz"],
    "s2": ["exp2/diagnosis_metrics.csv.gz"],
    "s3": ["exp2/state_control_metrics.csv.gz"],
    "s4": ["exp5/hospital_reversal.csv.gz"],
    "s5": ["exp5/calibration_bins.csv.gz", "exp5/probability_contrasts.csv.gz", "exp5/calibration_maps.csv.gz"],
    "s6": ["exp5/probability_contrasts.csv.gz", "exp5/hospital_eligibility.csv", "exp5/calibration_maps.csv.gz"],
    "s7": ["exp4/age_transfer_contrasts.csv.gz"],
}
PURPOSE = {
    "fig1a": ("Study concept", "Clinical concept schematic"),
    "fig1b": ("Four-input internal discrimination", "Grouped violin"),
    "fig1c": ("Internal observation gain by model and window", "Box and window points"),
    "fig2a": ("Matching balance", "Horizontal paired bars and ranges"),
    "fig2b": ("Matched gains", "Paired bars and P10–P90 whiskers"),
    "fig2c": ("Original versus matched observation gain", "Split violin"),
    "fig2d": ("State enhancement at 24 h", "Horizontal dual box and model points"),
    "fig3a": ("Combined and observation gain", "Split violin"),
    "fig3b": ("Treatment gain distribution", "Horizontal density scatter"),
    "fig3c": ("External minus internal observation gain", "Box and window points"),
    "fig4a": ("Age-stratum observation gain", "Split violin"),
    "fig4b": ("Oldest minus youngest age gain", "Horizontal split violin"),
    "fig4c": ("External minus internal age gap", "Box and window points"),
    "fig5a": ("Calibrated Brier difference by environment", "Split violin"),
    "fig5b": ("Hospital distribution of calibrated Brier difference", "Ridge and model points"),
    "fig5c": ("Observation gain versus Brier difference", "Model points with marginal 95% hospital bootstrap intervals"),
    "s1": ("Admission context", "Horizontal boxes"),
    "s2": ("Recorded diagnosis", "Horizontal boxes"),
    "s3": ("Absolute AUROC before and after state enhancement", "Grouped boxes"),
    "s4": ("Hospital-level reversal rate", "Ridges"),
    "s5": ("Probability reliability", "Reliability curves"),
    "s6": ("Stringent hospital eligibility", "Grouped boxes"),
    "s7": ("Hospital-level age gap change", "Boxes and window points"),
}
NOTES = {
    "fig1b": "125 algorithm-window-seed AUROCs per task and input group.",
    "fig1c": "25 window-seed values per task-model box; P10–P90 whiskers; five window-specific five-seed medians.",
    "fig2a": "Median absolute SMD and actual range across 125 final task-window-seed evaluation groups; 107 pass and 18 fail.",
    "fig2b": "Eligible matched configurations only (535); median bar and P10–P90 whisker.",
    "fig2c": "Original and matched values are paired on the same 535 eligible configurations.",
    "fig2d": "Five models × five seeds per condition and task at 24 h; model points are five-seed means.",
    "fig3a": "625 model-window-seed configurations per metric; combined = treatment + observation.",
    "fig3b": "625 task-model-window-seed treatment gains per five-task panel.",
    "fig3c": "Each of 625 configurations is an equal-hospital mean of eligible external-minus-internal gains; box is across 25 window-seed values per task-model.",
    "fig4a": "Eligible internal/external pooled age-stratum configuration pairs; external pooled patient population.",
    "fig4b": "Both environments use common eligible task-model-window-seed age-gap configurations.",
    "fig4c": "625 eligible paired external-pooled minus internal age-gap configurations.",
    "fig5a": "At 24 h, 25 model-seed configurations per task-environment; external configuration is an equal-hospital mean.",
    "fig5b": "Per hospital, five-seed mean within each model; ridge is five-model equal mean on common eligible hospitals.",
    "fig5c": "Per model, five-seed mean per common eligible hospital; each marginal 95% interval uses the same 5000 hospital bootstrap draws, seed 20261130.",
    "s5": "Source-calibrated predictions; within-hospital bin fractions followed by equal-hospital and five-seed mean.",
}
ROWS = []
for big, rows in COMPOSITION.items():
    for idx, row in enumerate(rows):
        widths = [SIZE[p][0] for p in row]
        height = SIZE[row[0]][1]
        assert all(SIZE[p][1] == height for p in row)
        assert sum(widths) + GAP * (len(row)-1) == CANVAS_MM
        ROWS.append({"id": f"{big}-row-{idx+1}", "target_width": CANVAS_MM,
                     "target_height": height,
                     "horizontal_gaps": [GAP] * (len(row)-1),
                     "figures": row})
plan = {
    "version": 2, "units": "mm", "publication_override": None,
    "size_source": "user_180mm_square_canvas",
    "vertical_gap": VERTICAL_GAP, "rows": ROWS,
    "composites": {k: {"width": CANVAS_MM, "height": sum(SIZE[r[0]][1] for r in rows)
                    + VERTICAL_GAP*(len(rows)-1), "rows": rows}
                   for k, rows in COMPOSITION.items()},
    "figures": [{"id": k, "directory": f"code/fig/{k}", "width": v[0],
                 "height": v[1], "size_source": "user_layout"} for k, v in SIZE.items()],
}
(ROOT/"layout-plan.yaml").write_text(yaml.safe_dump(plan, allow_unicode=True, sort_keys=False))
for panel, (w, h) in SIZE.items():
    purpose, expression = PURPOSE[panel]
    sources = [f"code/outputs/{p}" for p in SOURCE[panel]]
    if panel in {"fig5a", "fig5b", "fig5c", "s5", "s6"}:
        sources.append("code/outputs/calibration/<task>/24h/<model>/seed<seed>/<predictor>_<dataset>_predictions.csv.gz")
    spec = {
        "version": 2, "figure_id": panel, "purpose": purpose,
        "expression": expression,
        "arrangement": next((f"{big} {i+1}" for big, rows in COMPOSITION.items()
                              for i, row in enumerate(rows) if panel in row), "supplementary"),
        "data": {
            "plot_data": None if panel == "fig1a" else f"code/fig/{panel}/plot_data.csv.gz",
            "frozen_sources": sources,
            "filters": "Five tasks; five models; five windows and five seeds unless explicitly 24 h",
            "statistical_notes": NOTES.get(panel, "Directly plotted eligible formal configurations."),
        },
        "layout": {"units": "mm", "width": w, "height": h,
                   "size_source": "user_layout", "dpi": 500},
        "style": {"font_library": "skill:references/font-library.yaml",
                  "color_library": "code/fig/style.py",
                  "visual_template": "Original Fig. 1–5 / code/fig/style.py"},
        "exceptions": ["User-specified original PNAS palette overrides skill default color library."],
        "reproduce": f"PYTHONDONTWRITEBYTECODE=1 python fig/{panel}/plot_{panel}.py",
    }
    (ROOT/panel/"figure.yaml").write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False))
