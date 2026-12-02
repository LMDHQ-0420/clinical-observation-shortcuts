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
    "fig1a": ("Clinical Record Gain Decomposition", "Clinical concept schematic"),
    "fig1b": ("Four-Input Internal Discrimination", "Grouped violin"),
    "fig1c": ("Internal OPG By Algorithm And Landmark Time", "Box And Landmark Points"),
    "fig2a": ("Matching Balance", "Horizontal paired bars and ranges"),
    "fig2b": ("Matched Predictive Gains", "Paired bars and P10–P90 whiskers"),
    "fig2c": ("Original Versus Matched Cohort OPG", "Split violin"),
    "fig2d": ("State Enhancement At 24 h", "Horizontal Dual Box And Algorithm Points"),
    "fig3a": ("CPG and OPG", "Split violin"),
    "fig3b": ("TPG distribution", "Horizontal density scatter"),
    "fig3c": ("OPG Transfer Change", "Box And Landmark Points"),
    "fig4a": ("Age-Stratum OPG", "Split violin"),
    "fig4b": ("OPG Age Gap", "Horizontal split violin"),
    "fig4c": ("OPG Age Gap Change", "Box And Landmark Points"),
    "fig5a": ("Calibrated Brier Score Difference By Environment", "Split violin"),
    "fig5b": ("Hospital Distribution Of Calibrated Brier Score Difference", "Ridge And Algorithm Points"),
    "fig5c": ("OPG Versus Brier Score Difference", "Algorithm Points With Marginal 95% Hospital Bootstrap Intervals"),
    "s1": ("Admission Context", "Horizontal boxes"),
    "s2": ("Recorded Diagnosis", "Horizontal boxes"),
    "s3": ("Absolute AUROC Before And After State Enhancement", "Grouped boxes"),
    "s4": ("OPG Reversal Rate", "Ridges"),
    "s5": ("Probability Reliability", "Reliability curves"),
    "s6": ("Stringent Hospital Eligibility", "Grouped boxes"),
    "s7": ("OPG Age Gap Change", "Boxes And Landmark Points"),
}
NOTES = {
    "fig1b": "125 algorithm-landmark-seed AUROCs per task and input group.",
    "fig1c": "25 landmark-seed values per task-algorithm box; P10–P90 whiskers; five landmark-specific five-seed medians.",
    "fig2a": "Median absolute SMD and actual range across 125 final task-landmark-seed evaluation groups; 107 pass and 18 fail.",
    "fig2b": "Eligible matched configurations only (535); median bar and P10–P90 whisker.",
    "fig2c": "Original and matched values are paired on the same 535 eligible configurations.",
    "fig2d": "Five algorithms × five seeds per state representation and task at the 24 h landmark; algorithm points are five-seed means.",
    "fig3a": "625 algorithm-landmark-seed configurations per metric; CPG = TPG + OPG.",
    "fig3b": "625 task-algorithm-landmark-seed TPG values per five-task panel.",
    "fig3c": "Each of 625 configurations is an equal-hospital mean of eligible external-minus-internal OPG values; box is across 25 landmark-seed values per task-algorithm.",
    "fig4a": "Eligible internal/external pooled age-stratum configuration pairs; external pooled patient population.",
    "fig4b": "Both environments use common eligible task-algorithm-landmark-seed age-gap configurations.",
    "fig4c": "625 eligible paired external-pooled minus internal age-gap configurations.",
    "fig5a": "At the 24 h landmark, 25 algorithm-seed configurations per task-environment; the external configuration is an equal-hospital mean.",
    "fig5b": "Per hospital, five-seed mean within each algorithm; ridge is a five-algorithm equal mean on common eligible hospitals.",
    "fig5c": "Per algorithm, five-seed mean per common eligible hospital; each marginal 95% interval uses the same 5000 hospital bootstrap draws, seed 20261130.",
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
    "size_source": "user_180mm_manual_panel_plan",
    "vertical_gap": VERTICAL_GAP, "rows": ROWS,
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
            "filters": "Five outcomes; five algorithms; five prediction landmarks and five seeds unless explicitly 24 h",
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
