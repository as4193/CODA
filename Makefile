# CODA: one-command entry points (see README.md)
.PHONY: setup data test demo all nasa clean-results
setup:          ## create .venv with Python 3.11 and the pinned packages
	scripts/setup.sh
data:           ## download the Server Machine Dataset (checksum-verified)
	scripts/get_smd.sh
test: setup     ## unit tests (tests that need a dataset skip themselves if it is missing)
	.venv/bin/python -m pytest -q tests
demo: setup     ## end-to-end on one machine in a few minutes: copied threshold vs CODA
	scripts/demo.sh
all: setup      ## full main experiment, 140 models (many hours; resumable)
	scripts/run_all.sh
nasa: setup     ## full experiment including the NASA datasets
	scripts/run_all.sh nasa
clean-results:  ## remove generated results (keeps downloaded data)
	rm -rf results/demo results/scores_* results/e4_*.csv results/logs
