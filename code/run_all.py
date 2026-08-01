"""
FTEI x Econometrica -- v1.0 One-Shot Reproducibility Orchestrator
==================================================================
Paper:   "A Spectral-Entropy Diagnostic of Volatility in the Frequency
         Domain: Asymptotic Theory and Evidence from Equity Markets"
Authors: Hongjun Gou (ICBC) + Yongjun Hua (Chongqing University)
Target:  Econometrica

This script executes the complete v1.0 reproducibility pipeline. It
runs each empirical + Monte Carlo module in a deterministic order,
logs the wall-clock time and exit status of every stage, and refuses
to proceed if any upstream artefact is missing.

Design rules
------------
1. Idempotent : re-running is safe; existing outputs are overwritten.
2. Independent: each stage reads only from data/raw/ and its own
                declared upstream results.
3. Auditable : every stage prints its exact command line and writes
                a JSON status record to results/_pipeline_status.json.
4. Fail-fast : any non-zero exit code aborts the pipeline.

Execution stages
----------------
    Stage 0  data download (Yahoo + FRED + CBOE placebo)
    Stage 1  main empirical (FTEI-M/R1/R2 canonical regression)
    Stage 2  identification (VIX_{t+22} + CBOE placebo + Whittle d-hat)
    Stage 3  robustness (subsample + alt-proxies + Andrews HAC)
    Stage 4  persistence (Monte Carlo: symmetric + asymmetric + Student-t)
    Stage 5  theory MC (three-regime CLT coverage + BC3)
    Stage 6  OOS (HAR-RV forecast comparison)
    Stage 7  LaTeX build (main + OS + AOM)

Usage
-----
    python code/run_all.py                 # run all stages
    python code/run_all.py --stage 1       # run only stage 1
    python code/run_all.py --skip 4,5      # skip Monte Carlo stages
    python code/run_all.py --dry-run       # print plan, execute nothing
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

# Force UTF-8 stdout on Windows consoles that default to GBK/cp936. The
# pipeline log prints Unicode path components (Chinese) + math glyphs (β, ²);
# without this reviewers on Chinese-Windows hit UnicodeEncodeError.
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)
if hasattr(sys.stderr, "buffer"):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent               # code/
ROOT = HERE.parent                                    # submission_v1_0/
DATA_RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
STATUS_JSON = RESULTS / "_pipeline_status.json"
PY = sys.executable  # inherit calling python; the Alan setup uses
                     # C:/Users/dyzchina/.openclaw/workspace/
                     #   gpt_academic/venv_gpt_acad/Scripts/python.exe


# ---------------------------------------------------------------------------
# Stage descriptor
# ---------------------------------------------------------------------------
class Stage:
    """One pipeline stage: name, script list, upstream requirements."""

    def __init__(
        self,
        idx: int,
        name: str,
        commands: List[List[str]],
        needs: Optional[List[Path]] = None,
        produces: Optional[List[Path]] = None,
        note: str = "",
    ):
        self.idx = idx
        self.name = name
        self.commands = commands
        self.needs = needs or []
        self.produces = produces or []
        self.note = note

    def check_upstream(self) -> Optional[str]:
        for p in self.needs:
            if not p.exists():
                return f"missing upstream artefact: {p}"
        return None


# ---------------------------------------------------------------------------
# Pipeline definition
# ---------------------------------------------------------------------------
def build_pipeline() -> List[Stage]:
    return [
        Stage(
            0, "data_download",
            [
                [PY, str(HERE / "download_data.py")],
                [PY, str(HERE / "download_placebo_data.py")],
            ],
            needs=[HERE / ".env"],   # FRED_API_KEY loader
            produces=[DATA_RAW / "MANIFEST.json",
                      DATA_RAW / "MANIFEST_placebo.json"],
            note="Yahoo + FRED + CBOE placebo (25 datasets)",
        ),
        Stage(
            1, "main_empirical",
            [
                [PY, str(HERE / "ftei_main_v1_2.py")],
                [PY, str(HERE / "regen_beta_vix_family.py")],
            ],
            needs=[DATA_RAW / "MANIFEST.json"],
            produces=[RESULTS / "main"],
            note="FTEI-family (M/R1/R2) canonical regression on three US indices; "
                 "output = results/main/tables/regression_family.{csv,tex}. "
                 "NB: ftei_main.py is the v1.0 spurious baseline and is NOT invoked.",
        ),
        Stage(
            2, "identification",
            [
                [PY, str(HERE / "compute_referee_response.py")],
                [PY, str(HERE / "compute_hac_andrews.py")],
                [PY, str(HERE / "compute_shimotsu_phillips_exact_lw.py")],
                [PY, str(HERE / "compute_qu_spurious_lm_test.py")],
            ],
            needs=[DATA_RAW / "MANIFEST_placebo.json",
                   RESULTS / "main"],
            produces=[RESULTS / "identification"],
            note="Referee-response modules A/B/C + HAC-Andrews + Whittle",
        ),
        Stage(
            3, "robustness",
            [
                [PY, str(HERE / "ftei_subsample_endogenous.py")],
                [PY, str(HERE / "ftei_subsample.py")],
                [PY, str(HERE / "compute_alt_proxies.py")],
                [PY, str(HERE / "compute_bootstrap_sensitivity.py")],
                [PY, str(HERE / "regen_table_subsample.py")],
                [PY, str(HERE / "ftei_crosscountry.py")],
                [PY, str(HERE / "compute_bk_connectedness.py")],
                [PY, str(HERE / "compute_orthogonal_granger.py")],
                [PY, str(HERE / "compute_whittle_subsample.py")],
                [PY, str(HERE / "compute_joint_regression.py")],
                [PY, str(HERE / "panel_openness_interaction.py")],
                [PY, str(HERE / "panel_openness_interaction_R2.py")],
                [PY, str(HERE / "compute_openness_driscoll_kraay.py")],
                [PY, str(HERE / "appendix_r2_replication.py")],
            ],
            needs=[RESULTS / "main"],
            produces=[RESULTS / "robustness"],
            note="Subsample (Bai-Perron 2019 + 2008 GFC) + YZ/GK + int'l + BK GFEVD + Granger + openness",
        ),
        Stage(
            4, "persistence_mc",
            [
                [PY, str(HERE / "mc_asymmetric_garch.py")],
                [PY, str(HERE / "compute_studentt_innovation_mc.py")],
            ],
            needs=[HERE / "ftei_main.py"],
            produces=[RESULTS / "persistence"],
            note="Persistence channel MC: symmetric GARCH grid + EGARCH/GJR + Student-t",
        ),
        Stage(
            5, "theory_mc",
            [
                [PY, str(HERE / "mc_clt_coverage.py")],
                [PY, str(HERE / "ftei_montecarlo.py")],
                [PY, str(HERE / "ftei_montecarlo_v2.py")],
                [PY, str(HERE / "compute_bc3_regression.py")],
                [PY, str(HERE / "bc3_adaptive_algorithm1.py")],
            ],
            needs=[HERE / "ftei_main.py"],
            produces=[RESULTS / "theory_mc"],
            note="Three-regime CLT coverage MC + BC3 sensitivity",
        ),
        Stage(
            6, "oos_forecast",
            [
                [PY, str(HERE / "oos_forecast_har.py")],
                [PY, str(HERE / "oos_forecast_family.py")],
            ],
            needs=[RESULTS / "main"],
            produces=[RESULTS / "oos"],
            note="OOS HAR-RV forecast comparison (honest null)",
        ),
        Stage(
            7, "latex_build",
            [
                ["xelatex", "-interaction=nonstopmode", "ftei_econometrica.tex"],
                ["xelatex", "-interaction=nonstopmode", "ftei_econometrica.tex"],
                ["xelatex", "-interaction=nonstopmode", "online_supplement.tex"],
                ["xelatex", "-interaction=nonstopmode", "online_supplement.tex"],
            ],
            needs=[PAPER / "ftei_econometrica.tex",
                   PAPER / "online_supplement.tex"],
            produces=[PAPER / "ftei_econometrica.pdf",
                      PAPER / "online_supplement.pdf"],
            note="Two-pass xelatex for references (main + OS; AOM merged into OS §S.6 on 2026-07-29)",
        ),
    ]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_stage(stage: Stage, dry_run: bool, cwd: Path) -> Dict:
    print("\n" + "=" * 72)
    print(f"  Stage {stage.idx}: {stage.name}   ({stage.note})")
    print("=" * 72)

    upstream_error = stage.check_upstream()
    if upstream_error:
        print(f"    SKIP  {upstream_error}")
        return {"idx": stage.idx, "name": stage.name, "status": "skipped",
                "reason": upstream_error, "elapsed_s": 0.0}

    # Force UTF-8 IO in every child stage (Windows GBK-console guard).
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")

    t0 = time.time()
    for cmd in stage.commands:
        pretty = " ".join(str(c) for c in cmd)
        print(f"    $ {pretty}")
        if dry_run:
            continue
        proc = subprocess.run(cmd, cwd=str(cwd), env=env)
        if proc.returncode != 0:
            elapsed = time.time() - t0
            return {"idx": stage.idx, "name": stage.name, "status": "failed",
                    "returncode": proc.returncode, "elapsed_s": elapsed,
                    "failed_cmd": pretty}

    return {"idx": stage.idx, "name": stage.name, "status": "ok",
            "elapsed_s": time.time() - t0}


def main():
    parser = argparse.ArgumentParser(
        description="Run the FTEI v1.0 reproducibility pipeline"
    )
    parser.add_argument("--stage", type=int, default=None,
                        help="Run only this stage index (0-7)")
    parser.add_argument("--skip", type=str, default="",
                        help="Comma-separated stage indices to skip (e.g. 4,5)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print plan without executing")
    args = parser.parse_args()

    skip = {int(s) for s in args.skip.split(",") if s.strip()}
    stages = build_pipeline()

    if args.stage is not None:
        stages = [s for s in stages if s.idx == args.stage]

    RESULTS.mkdir(parents=True, exist_ok=True)

    report = {
        "run_at_utc": datetime.utcnow().isoformat() + "Z",
        "dry_run": args.dry_run,
        "stages": [],
    }

    for st in stages:
        if st.idx in skip:
            print(f"\n  [SKIP requested] Stage {st.idx}: {st.name}")
            report["stages"].append({"idx": st.idx, "name": st.name,
                                     "status": "user-skipped"})
            continue
        stage_report = run_stage(st, args.dry_run, cwd=(HERE if st.name != "latex_build" else PAPER))
        report["stages"].append(stage_report)
        if stage_report["status"] == "failed":
            print(f"\n[ABORT] Stage {st.idx} failed on: {stage_report['failed_cmd']}")
            break

    with open(STATUS_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 72)
    print(f"  Pipeline complete. Status -> {STATUS_JSON}")
    print("=" * 72)


if __name__ == "__main__":
    main()
