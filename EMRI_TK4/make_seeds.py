"""EMRI entry point of tk4/seeds.py (CPU seeds; config.py here sets the grid and installs the TK4 deviation)."""
import config  # noqa: F401  (repo root on sys.path, TK4 installed)
from tk4.seeds import main

if __name__ == "__main__":
    main()
