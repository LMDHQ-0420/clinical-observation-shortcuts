#!/usr/bin/env python3
"""Render all 16 main panels, seven supplementary panels, and five composites."""
from panels import SIZE, COMPOSITION, render_panel, render_composite


def main():
    for panel in SIZE:
        print("render", panel, flush=True)
        render_panel(panel)
    for composite in COMPOSITION:
        print("assemble", composite, flush=True)
        render_composite(composite)


if __name__ == "__main__":
    main()
