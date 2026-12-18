from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from equity.experiment import run
from equity.reporting import generate_report

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true", help="Small pipeline check; not final evidence")
args = parser.parse_args()
output = run(ROOT, smoke=args.smoke)
generate_report(ROOT, output)
