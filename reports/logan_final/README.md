> **Historical results only.** This directory records the earlier chronological/2023 evaluation. The current notebook now writes shared game-grouped CV results to `../logan_shared_cv/`. Do not combine these old metrics, PDFs, slides, or figures with the current split.

# Logan evaluation findings

All findings are development results on 823 attempts from 2023. Test seasons 2024–2025 remain locked.

The TensorFlow logistic reference reached log loss 0.6226, Brier score 0.2175, and ROC-AUC 0.6945. The lowest raw validation log loss in this fixed-configuration run was 0.6200 for TensorFlow network. This alone does not establish a reliable improvement or determine the team's final model.

Historical out-of-fold sigmoid calibration changed logistic log loss from 0.6226 to 0.6229. Paired game-bootstrap improvement (raw minus calibrated) was -0.0003, with 95% interval [-0.0016, +0.0008]. The historical mapping had slope 0.983 and intercept -0.030. The diagnostic slope on 2023 was 1.485 before calibration and 1.510 afterward. Diagnostic coefficients were not used to transform predictions.

The largest individual permutation effect for the logistic reference was ydstogo: mean log-loss increase 0.1164, shuffle SD 0.0133. This measures predictive reliance rather than causality. Quarter and clock were also shuffled together.

See subgroup_metrics.csv for counts, observed/predicted rates, log loss, Brier score, and AUC by distance, field position, and score situation. Different prevalences and small groups complicate direct comparisons of subgroup losses.

Limitations: fixed five-feature candidates; historical settings selected on these folds; repeated development use of 2023; network runtime differences; no final test results. Conversion prediction alone cannot establish optimal punt/kick/go-for-it decisions.


## Deliverables and reproduction

- `../../notebooks/05_logan_evaluation.ipynb`: executed, 22 numbered cells; sole owner Logan Calder.
- `logan_report_sections.txt`: copy into the team Google Doc; scoped development Methods, Results, Discussion, and Contributions.
- `logan_report_sections.pdf`: two-page formatted copy of those excerpts, not the complete team report.
- `logan_evaluation_slides.pdf`: four slides for Logan's portion, not the full team presentation.
- `logan_presentation_notes.txt`: approximately three-minute script and Q&A preparation.
- Figures 01–04 and CSV exports: calibration, subgroup, importance, and model-comparison evidence.
- `requirements-evaluation.txt`: exact versions used for this run; install into an isolated Python 3.12 environment if reproducing separately from the team environment.

Run all notebook cells in order from the repository root or notebooks directory. The first run uses the existing raw cache if available, or downloads only 2015–2023. Local data remain under ignored data/logan_final/. The notebook regenerates analysis outputs; report prose and slide files are the reviewed snapshot of this run.

The shared preprocessing supports 28 features, but this evaluation intentionally fixes the five core features. Do not pool these rows with expanded-feature model results without labeling the feature set. The TensorFlow logistic reference computes logits, loss and automatic gradients in TensorFlow, with SciPy L-BFGS as its optimizer. Teammate notebooks retain their existing implementations.

Before final submission, incorporate the team's frozen feature/model choices and final held-out results. Do not present these 2023 validation results as 2024–2025 test findings. The full team report and deck still require the other members' sections.
