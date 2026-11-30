#!/usr/bin/env python3
"""Render all standalone v3 panels, legends, extensions, and vector composites."""
from v3_figures import SIZES, COMPOSITION, render_panel, render_composite

def main():
    for name in SIZES:
        print('render',name,flush=True); render_panel(name)
    for name in COMPOSITION:
        print('assemble',name,flush=True); render_composite(name)
if __name__=='__main__': main()
