# Final Figure Set

This release uses Clinical Record Gain Decomposition (CRGD): CPG = TPG + OPG, with all three metrics defined as signed AUROC differences on aligned patients. Brier Score Difference is an independent probability-error contrast. Frozen source tables retain their historical column names; `fig/prepare_data.py` translates them once at read time.

The current figure release is generated from frozen `outputs/exp1`–`outputs/exp5` formal result tables and restricted `outputs/calibration` predictions. Fig. 5 reapplies the 250 frozen source-validation mappings in memory and recalculates AUROC/Brier without fitting. It does not train models or fit calibration maps. The only final, shareable panel data are `fig/<panel>/plot_data.csv.gz`; these tables contain no patient identifiers or patient-level probabilities.

From the repository root (`code/`):

```bash
PYTHONDONTWRITEBYTECODE=1 python fig/prepare_data.py
PYTHONDONTWRITEBYTECODE=1 python fig/write_metadata.py
PYTHONDONTWRITEBYTECODE=1 python fig/build_figures.py
PYTHONDONTWRITEBYTECODE=1 python fig/qa.py
```

An individual panel can be regenerated with `PYTHONDONTWRITEBYTECODE=1 python fig/fig5c/plot_fig5c.py` after preparing its direct plot data. The 23 panels are delivered individually for manual assembly; the build command does not create composites. Each panel has PDF, SVG, 500 dpi PNG, a `figure.yaml`, and a `qa-report.json`. Main-panel legends are exported separately in one horizontal row where used; supplementary-figure legends are integrated into their panels. Fig. 2d has separate `fig2d-legend-condition` (box colours) and `fig2d-legend-model` (algorithm points) files in each output format. See `terminology.md` for the official bilingual terminology, `captions.md` for bilingual captions and `source_manifest.json` for formal source file hashes and row counts.

The `fig/` directory contains only the final 23 panel folders and their shared plotting, preparation, metadata, and QA files. Each panel folder contains its plotting table and standalone render entrypoint; shared drawing code lives at the root of `fig/`.
