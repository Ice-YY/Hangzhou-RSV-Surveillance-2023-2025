#!/usr/bin/env python3
"""Run the complete de-identified statistical, wastewater, forecasting, and Figure S2 reproduction pipeline.

Usage:
    python -B run_all.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("Step 1/3: Clinical Tables 1-3, S2, and Hospital-Standardized Sensitivity", ROOT / "scripts" / "01_reproduce_clinical_tables.py"),
    ("Step 2/3: Table S1 Half-Year Testing-Volume Sensitivity", ROOT / "scripts" / "02_reproduce_table_s1.py"),
    ("Step 3/3: Table 4 Wastewater Concordance, Table S5 Forecasting, and Figure S2", ROOT / "scripts" / "03_reproduce_wastewater_and_forecast.py"),
]


def main() -> int:
    t0 = time.perf_counter()
    for title, script in STEPS:
        print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)
        res = subprocess.run([sys.executable, "-B", str(script)], cwd=str(ROOT))
        if res.returncode != 0:
            print(f"[ERROR] {script.name} exited with code {res.returncode}", file=sys.stderr)
            return res.returncode
    elapsed = time.perf_counter() - t0
    print(f"\n{'=' * 78}\n[SUCCESS] Full reproduction pipeline completed in {elapsed:.1f}s.\n{'=' * 78}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
