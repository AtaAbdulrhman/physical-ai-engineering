"""Small helpers shared by the course notebooks.

Everything here is short on purpose: open it and read it. Each helper is
explained in the notebook where it is first used.
"""
from pathlib import Path

from .sim import ASSETS, load, render, show_image, show_video, Recorder
from .ik import solve_ik

REPO = Path(__file__).resolve().parent.parent   # the course folder
DATA_DIR = REPO / "data"                         # datasets you record (not committed to git)

__all__ = ["REPO", "DATA_DIR", "ASSETS", "load", "render", "show_image", "show_video", "Recorder", "solve_ik"]
