# =====================================================================
# FTEI x Econometrica -- v1.0 Reproducibility Makefile
# =====================================================================
# High-level targets that wrap `run_all.py`. Useful when a reviewer
# wants to reproduce a specific figure or table without executing the
# full pipeline (which is O(1-2h) on a modern laptop).
#
# Usage:
#   make               # equivalent to `make all`
#   make all           # run every stage
#   make data          # only download data (Stage 0)
#   make main          # only main empirical (Stage 1)
#   make identification# only identification analysis (Stage 2)
#   make robustness    # only robustness suite (Stage 3)
#   make persistence   # only persistence Monte Carlo (Stage 4)
#   make theory        # only theory Monte Carlo (Stage 5)
#   make oos           # only OOS forecast comparison (Stage 6)
#   make paper         # only LaTeX build (Stage 7)
#   make dry-run       # print pipeline plan without executing
#   make clean         # remove pipeline status file and LaTeX aux files
#   make check         # verify that MANIFESTs exist and are readable
# =====================================================================

PYTHON ?= python

.PHONY: all data main identification robustness persistence theory oos \
        paper dry-run clean check

all:
	$(PYTHON) code/run_all.py

data:
	$(PYTHON) code/run_all.py --stage 0

main: data
	$(PYTHON) code/run_all.py --stage 1

identification: main
	$(PYTHON) code/run_all.py --stage 2

robustness: main
	$(PYTHON) code/run_all.py --stage 3

persistence:
	$(PYTHON) code/run_all.py --stage 4

theory:
	$(PYTHON) code/run_all.py --stage 5

oos: main
	$(PYTHON) code/run_all.py --stage 6

paper:
	$(PYTHON) code/run_all.py --stage 7

dry-run:
	$(PYTHON) code/run_all.py --dry-run

check:
	@test -f data/raw/MANIFEST.json          || (echo "MISSING data/raw/MANIFEST.json"          ; exit 1)
	@test -f data/raw/MANIFEST_placebo.json  || (echo "MISSING data/raw/MANIFEST_placebo.json"  ; exit 1)
	@echo "OK: both MANIFEST files present"

clean:
	rm -f results/_pipeline_status.json
	rm -f paper/*.aux paper/*.log paper/*.out paper/*.toc paper/*.bbl paper/*.blg
