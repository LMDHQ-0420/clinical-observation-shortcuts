#!/usr/bin/env python3
"""Reproduce this panel from its final fig-local plotting table."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panels import render_panel
if __name__ == "__main__": render_panel("fig2c")
