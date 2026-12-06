# Critical updates for Project Final 207 (1).docx

These are replacements, not extra sections. The five-page body can stay short; figures and detailed tables may go in the appendix. The attached Word document has not been edited.

## 1. Use one evaluation protocol throughout

Jordan's section 3.1 is current, but the abstract, related-work comparison, 3.3 interpretation, 4.6, 5.1, conclusion, and Table A6 still describe chronological evaluation. Replace the old 4,887 / 823 / 1,723 split with 5,918 development attempts and 1,515 reserved test attempts. There is no standalone 2023 validation set. The new design evaluates new games within represented seasons, not future-season forecasting.

**Short replacement for abstract/design:**

We model fourth-down conversion probabilities from pre-snap information using 7,433 NFL attempts from 2015–2025. We reserve 20% of games for final testing (1,515 attempts) and compare models using the same five game-grouped cross-validation folds on 5,918 development attempts. Preprocessing is fitted within each training fold. Logistic regression with core and season-to-date features has the lowest mean CV log loss (0.6422), versus 0.6441 for core logistic regression, but its descriptive game-bootstrap improvement interval includes zero. Nested calibration shows no clear benefit for the core reference. Final test results are not reported here.

## 2. Replace calibration methods and results, rather than relabeling them

**Section 4.6 replacement:**

For the core logistic reference, we generate five inner game-grouped out-of-fold prediction sets within each outer CV training fold and fit sigmoid calibration to those predictions. We apply that mapping only to the outer holdout. Thus neither its base model nor calibrator fits the holdout outcomes. We compare raw and calibrated OOF predictions using probability metrics and 2,000 paired whole-game bootstrap replicates. Subgroup analysis covers distance, field position, and score; permutation importance shuffles each outer holdout's predictors using its fitted reference model. Bootstrap intervals are descriptive development uncertainty, conditional on fitted predictions.

**Section 5.4 calibration replacement:**

Nested calibration did not clearly improve the core logistic reference: pooled OOF log loss changed from 0.644152 to 0.644160, with improvement −0.000008 and a 95% game-bootstrap interval of [−0.000107, 0.000092]. This experiment evaluates the core reference only; it does not establish a calibration result for all model families.

Replace Figure A2 with `01_calibration.png` here. Caption: “Raw and nested-calibrated core logistic predictions under five-fold game-grouped CV on 5,918 development attempts. Error bars show descriptive game-bootstrap intervals within prediction bins.” Delete the old 2023 diagnostic slopes (1.485/1.510).

## 3. The long-yardage conclusion reverses

The old text says long attempts were overpredicted (17.9% versus 7.2%, n=69). Those were 2023-only results. Under shared CV, 11+ yard attempts are **underpredicted** (18.0% versus 21.4%, n=487). Do not retain the old conclusion or Table A5 under the new protocol.

**Section 5.4 subgroup replacement:**

The core logistic reference predicts 63.7% success for attempts requiring at most two yards, compared with 65.3% observed (n=3,166). At 11+ yards, predicted success is 18.0% versus 21.4% observed (n=487). Aggregate calibration can therefore conceal subgroup discrepancies. Yards to go remains the strongest core-reference permutation predictor, with mean held-out log-loss increase 0.0975; this measures predictive reliance rather than causality.

Use `02_subgroups.png` or the core rows of `subgroup_metrics.csv` for Table A5. Replace old importance values if retained. The training EDA figure may remain explicitly labeled as historical milestone EDA (2015–2022); it is not EDA confined to the new CV training fold.

## 4. Do not pool older model results with shared CV

The 0.6200/0.6226 five-feature results and Emily's 0.6194/0.6276 expanded results in the attached document use the old 2023 protocol. They cannot populate the current CV comparison table. The shared feature universe has 45 predictors, not 28; encoded dimensions depend on the fitted feature set and fold. Old 102-input TensorFlow settings must be labeled as a historical experiment or replaced with the relevant current implementation. Logan's current diagnostic reference matches Ariel's sklearn logistic model, not the earlier TensorFlow reference. Ariel's neural models supply the TensorFlow work.

For current comparisons use `model_comparison.csv` (mean CV loss column). There is no random-forest export in Ariel's shared-CV candidate file; Emily must supply a migrated result if the forest is presented as part of the final common-protocol comparison. Do not invent a CV or test score. The old 2023 model experiments can be omitted from the short main body or explicitly separated in the appendix.

**Short conclusion replacement:**

Core logistic regression remains a strong reference. Adding season-to-date features gives the lowest development CV loss among the evaluated candidates, but the estimated gain is small and its descriptive uncertainty interval includes zero. Nested recalibration does not clearly improve the core reference, and subgroup discrepancies remain. Selection of attempted conversions, excluded penalties, and model selection on development folds limit generalization. Final conclusions require the reserved-test evaluation; conversion probability alone does not establish the optimal fourth-down action.
