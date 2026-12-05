"""IMRI entry point of hyb4/fisher_at_best.py (config.py here sets the grid and installs the HYB4 deviation). See that file."""
import config  # noqa: F401  (repo root on sys.path, HYB4 installed)
from hyb4.fisher_at_best import main

if __name__ == "__main__":
    main()
