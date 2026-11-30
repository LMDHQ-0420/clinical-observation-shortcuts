"""Strict reader for landmark v3 prepared figure tables."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'outputs'/'figure_data'
def panel(name):
    path=DATA/(name+'.csv.gz')
    if not path.is_file(): raise FileNotFoundError(f'Run python scripts/prepare_figure_data.py first: {path}')
    return pd.read_csv(path)
