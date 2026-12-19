from pathlib import Path
from dataclasses import replace
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from equity.config import Config
from equity.experiment import run
from equity.reporting import generate_report

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true", help="Small pipeline check; not final evidence")
parser.add_argument("--universe", choices=["share_volume", "dollar_volume"], default="share_volume",
                    help="Formation-period ranking for the fixed 100-name universe")
parser.add_argument("--output", default=None, help="Output folder (default: results)")
parser.add_argument("--no-report", action="store_true",
                    help="Skip report/notebook generation (robustness runs)")
args = parser.parse_args()
config = replace(Config(), universe_metric=args.universe)
robustness = args.universe != "share_volume"
output = run(ROOT, config=config, smoke=args.smoke, output_name=args.output,
             save_detail=not robustness)
if not args.no_report and not robustness:
    generate_report(ROOT, output)
