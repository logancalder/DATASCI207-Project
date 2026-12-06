# Logan shared-CV results

The shared split reserves 1,409 plays in 508 games and uses 5,533 development attempts across five game-grouped folds. There is no separate 2023 validation set. This evaluates new games within represented seasons, not forecasting new seasons.

The core logistic reference has mean fold log loss 0.6423, pooled OOF log loss 0.6423, Brier 0.2256, and ROC-AUC 0.6654. Among the imported candidates, Logistic regression / Core + season-to-date has the lowest mean fold loss (0.6407); its pooled improvement over the reference is +0.0016, with descriptive game-bootstrap interval [-0.0004, +0.0036]. These are development comparisons subject to model selection.

Nested sigmoid calibration of the core logistic reference changes mean fold loss from 0.6423 to 0.6423. Pooled improvement is +0.000018, with interval [-0.000117, +0.000168]. This experiment concerns this reference only.

For ≤2 yards, observed/predicted success is 65.7%/64.2% (n=2984). At 11+ yards it is 21.4%/17.7% (n=448). These replace the former 2023-only subgroup values.

The strongest core-reference permutation effect is ydstogo: loss increase 0.1004, shuffle SD 0.0043. This is predictive reliance, not causality.

Final test metrics were not computed. Freeze the chosen model and calibration policy before using reserved test games. Imported candidate hyperparameters were selected using these development folds; bootstrap intervals do not correct selection bias or account fully for overlapping training sets.
