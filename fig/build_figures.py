#!/usr/bin/env python3
"""Render the 16 main panels and seven supplementary panels individually."""
from panels import SIZE, render_panel


def main():
    for panel in SIZE:
        print("render", panel, flush=True)
        render_panel(panel)


if __name__ == "__main__":
    main()
