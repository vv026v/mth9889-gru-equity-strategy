"""Regenerate presentation artifacts from existing audited numerical results."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from equity.reporting import generate_report
generate_report(ROOT, ROOT / "results")
