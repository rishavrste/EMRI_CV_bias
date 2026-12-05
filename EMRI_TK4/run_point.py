"""EMRI entry point of tk4/run_point.py: CPU seed + GPU LM of the given points (config.py here sets the grid and
installs the TK4 deviation).   python run_point.py --points 4 [--seed-only] [--arm ladder]"""
import config  # noqa: F401  (repo root on sys.path, TK4 installed)
from tk4.run_point import main

if __name__ == "__main__":
    main()
