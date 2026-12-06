# Logan evaluation under shared CV

Owner: Logan Calder. Source: `../../notebooks/05_logan_evaluation.ipynb`.

- 5,918 development attempts; 1,515 reserved test attempts in 553 games.
- Shared split and five game-grouped folds use seed 42. No separate 2023 validation partition.
- Raw predictions for 18 candidate/feature combinations come from Ariel's saved OOF export. No teammate model search is rerun.
- The core sklearn logistic reference is independently refitted and matches exported predictions to floating-point precision.
- Calibration uses five inner grouped folds within each outer training fold. Outer holdout labels never fit their calibration mapping. This experiment is for the core logistic reference only.
- Subgroup summaries use OOF predictions; permutation importance uses each core reference model on its own holdout, with 30 shuffles.
- Game-bootstrap comparisons use 2,000 replicates. Intervals are conditional development diagnostics, not selection-adjusted or independent final-test intervals.

## Files

`model_comparison.csv`: mean five-fold log loss, fold SD, pooled metrics, and paired pooled-loss intervals. Rank using mean CV loss; distinguish it from pooled loss.

`development_fold_manifest.csv`, `fold_audit.csv`, `nested_calibration_audit.csv`: exact rows/folds and isolation checks.

`calibration_metrics.csv`, `calibration_fold_metrics.csv`, `calibration_bootstrap.csv`: raw versus nested sigmoid calibration.

`reference_oof_predictions.csv`, `subgroup_metrics.csv`, `reliability_bins.csv`, `permutation_importance.csv`, `permutation_repeats.csv`: evidence behind figures and prose.

`results_summary.md`: generated findings. `report_critical_updates.md`: concise replacements for the attached report. `run_metadata.json`: source hashes, runtime, seeds, and scope.

## Reproduce

Run the numbered notebook cells from the repository root or notebooks directory with the project environment. It reads full raw play-by-play from the optional ignored EDA cache, otherwise downloads each season. It rebuilds shared-filter attempts, reserves test games, then checks the imported OOF export before fitting. Changed source rows, labels, fold base rates, or reference probabilities fail an assertion instead of silently mixing experiments.

All three PNGs describe shared-CV development predictions. The old `../logan_final/` outputs remain historical. This run neither scores final test games nor claims generalization to unseen seasons. The new allocation includes seasons examined under earlier protocols, so avoid describing it as never previously seen by the project.
