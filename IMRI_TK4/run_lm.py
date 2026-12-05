"""IMRI entry point of tk4/run_lm.py (config.py here sets the grid and installs the TK4 deviation). See that file."""
import config  # noqa: F401  (repo root on sys.path, TK4 installed)
from tk4.run_lm import main

if __name__ == "__main__":
    main()
