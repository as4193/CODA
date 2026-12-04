Compact inputs of the final paper, written by `experiments/make_final.py --export` from `results/`
(git-ignored). `experiments/make_final.py` rebuilds `reports/final/gen/` from these files when
`results/` is absent. Run-level slices: e4 (method comparison), e5 (online baseline), e6 (probe
sources), auc, dominance (shift-dominance check), splits (windows per split), models, deltas (delta
sensitivity), w4 and w4_auc (stronger 4-bit models), boards.json.
