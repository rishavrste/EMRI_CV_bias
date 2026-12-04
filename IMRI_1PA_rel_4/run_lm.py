"""IMRI_1PA_rel_4 entry point of rel5_lm/run_lm.py (shared EMRI / IMRI code; config.py here sets the grid). See that file."""
import _setup  # noqa: F401  (repo root on sys.path)
from rel5_lm.run_lm import main

if __name__ == "__main__":
    main()
