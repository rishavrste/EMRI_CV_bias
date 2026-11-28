"""EMRI entry point of rel5_lm/fisher_at_best.py (shared EMRI / IMRI code; config.py here sets the grid). See that file."""
import _setup  # noqa: F401  (repo root on sys.path)
from rel5_lm.fisher_at_best import main

if __name__ == "__main__":
    main()
