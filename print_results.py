import sys

from planner.config import ROOT
from planner.report import print_report

if __name__ == "__main__":
    files = sys.argv[1:] or sorted((ROOT / "results").glob("*.csv"), key=lambda p: p.stat().st_mtime)
    print_report(files[-1]) if files else print("No results yet.")
