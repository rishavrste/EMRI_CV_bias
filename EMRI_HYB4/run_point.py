"""EMRI entry point of hyb4/run_point.py: CPU seed + GPU LM of the given points (config.py here sets the grid and
installs the HYB4 deviation).   python run_point.py --points 4 [--seed-only] [--arm ladder]"""
import config  # noqa: F401  (repo root on sys.path, HYB4 installed)
from hyb4.run_point import main

if __name__ == "__main__":
    main()
