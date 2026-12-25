"""Offline Calvano-style reference cell. Runs the original local tabular engine."""
import argparse
from pathlib import Path
from aer_phase1.runner import do_original

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--count", type=int, default=1000, choices=range(1,1001),metavar="1..1000")
    opt = parser.parse_args()
    out = opt.work.resolve()
    if "onedrive" in str(out).lower():
        parser.error("Choose a folder outside OneDrive.")
    out.mkdir(parents=True,exist_ok=True)
    print(do_original(out,10001,10001+opt.count,"reference-v1"),"reference sessions")
