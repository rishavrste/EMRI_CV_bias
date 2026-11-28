"""Imported first by every script here: puts the repo root (for the shared package rel5_lm) and EMRI_rel_4 (for its
config.py, the REL4_1 EMRI settings) on sys.path. This folder has no config.py of its own."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
sys.path.insert(1, str(HERE.parent / "EMRI_rel_4"))
