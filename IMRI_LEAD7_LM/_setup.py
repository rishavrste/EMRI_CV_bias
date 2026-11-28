"""Imported first by every entry script here: puts the repo root on sys.path, so the shared package rel5_lm
imports. This folder (with config.py, the IMRI LEAD7_CO settings) is already on sys.path as the script's own directory."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
