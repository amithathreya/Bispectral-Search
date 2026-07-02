"""Run the SAR/optical split script from the project root."""

from pathlib import Path
import runpy

SCRIPT = Path(__file__).resolve().parent / "scripts" / "split_sar_opt_pairs.py"

runpy.run_path(str(SCRIPT), run_name="__main__")
