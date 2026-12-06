# Logan shared-CV results

The shared split reserves 1,515 plays in 553 games and uses 5,918 development attempts across five game-grouped folds. There is no separate 2023 validation set. This evaluates new games within represented seasons, not forecasting new seasons.

The core logistic reference has mean fold log loss 0.6441, pooled OOF log loss 0.6442, Brier 0.2265, and ROC-AUC 0.6643. Among the imported candidates, Logistic regression / Core + season-to-date has the lowest mean fold loss (0.6422); its pooled improvement over the reference is +0.0020, with descriptive game-bootstrap interval [-0.0001, +0.0041]. These are development comparisons subject to model selection.

Nested sigmoid calibration of the core logistic reference changes mean fold loss from 0.6441 to 0.6442. Pooled improvement is -0.000008, with interval [-0.000107, +0.000092]. This experiment concerns this reference only.

For ≤2 yards, observed/predicted success is 65.3%/63.7% (n=3166). At 11+ yards it is 21.4%/18.0% (n=487). These replace the former 2023-only subgroup values.

The strongest core-reference permutation effect is ydstogo: loss increase 0.0975, shuffle SD 0.0042. This is predictive reliance, not causality.

Final test metrics were not computed. Freeze the chosen model and calibration policy before using reserved test games. Imported candidate hyperparameters were selected using these development folds; bootstrap intervals do not correct selection bias or account fully for overlapping training sets.
