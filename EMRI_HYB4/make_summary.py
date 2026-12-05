"""EMRI entry point of hyb4/make_summary.py (config.py here sets the grid and installs the HYB4 deviation). See that file."""
import config  # noqa: F401  (repo root on sys.path, HYB4 installed)
from hyb4.make_summary import main

if __name__ == "__main__":
    main()
