"""Run-environment guards and JSON output shared by the GPU scripts."""
import json
import os
import subprocess

import config as C


def check_branch():
    """Stop unless SuperKludge_r (the editable few install) is on config.SUPERKLUDGE_BRANCH, the branch whose 0PA and
    1PA rates the HYB4 override (deviation.py) was checked against."""
    branch = subprocess.run(["git", "-C", str(C.SUPERKLUDGE), "branch", "--show-current"],
                            capture_output=True, text=True).stdout.strip()
    print(f"SuperKludge_r branch: {branch}", flush=True)
    if branch != C.SUPERKLUDGE_BRANCH:
        raise SystemExit(f"SuperKludge_r is on {branch!r}, need {C.SUPERKLUDGE_BRANCH!r}")


def write_json(path, obj):
    """Write through a temporary file, so a walltime kill never leaves a half-written JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{path}.tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(f"{path}.tmp", path)
