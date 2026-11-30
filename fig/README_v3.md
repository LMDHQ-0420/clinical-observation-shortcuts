# Landmark v3 figure reproduction

From the repository root (`code/`):

```bash
python scripts/prepare_figure_data.py
python fig/write_metadata.py
python fig/build_delivery.py
python fig/qa_v3.py
python fig/package_v3.py
```

Each `fig/fig*/plot_fig*.py` or `fig/ext_*/plot_ext_*.py` renders its own panel and separate legend from `outputs/figure_data/`. Rendering reads no patient-level records, does not train or infer models, and does not fit or alter calibration maps. `fig/panel_manifest.json` identifies every panel, its final letter and position, data dependencies, source SHA-256, statistical unit, and rendering identity. `outputs/figure_statistics/` contains paired calibration contrasts, hospital bootstrap and curve summaries, plus provenance; `outputs/figure_data/` contains panel-ready configuration or hospital tables. The `fig/assembled/` PDF/SVG figures are drawn as editable vector objects from the same panel functions; PNG files are 500 dpi. The 190 mm width is a project working canvas.
