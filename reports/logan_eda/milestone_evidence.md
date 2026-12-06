# Logan EDA evidence for the final report

Source snapshot: 2026-12-06T02:01:18.388710+00:00.
Raw size: 484,254 rows and 372 columns.
Filtered size: 6,942 rows and 401 columns, including the added target.

Shared game-grouped development/test split:
                     split   seasons  examples  games
development (five-fold CV) 2016–2025      5533   2027
             reserved test 2016–2025      1409    508

All findings below concern the full development pool (2016–2025), excluding final test games.
- Development conversion rate: 54.08% across 5,533 attempts.
- Attempts requiring at most two yards: 53.93%.
- Conversion rate for ≤1 yard: 68.02%; 11+ yards: 21.43%.
- Missing entries across development predictors: 8,252.
- Duplicate development game/play identifiers: 0.
- Domain-range flags (may overlap): 0.
- Largest absolute numeric target correlation: ydstogo, r=-0.289.

Use 01_feature_distributions, 02_conversion_relationships, and 03_season_patterns as appendix figures; use 04_correlations if space permits. Refer to notebook captions for interpretation and caveats. No model-based importance or model results are claimed.

Limitations: selected conversion attempts; all penalties excluded; unadjusted associations; within-game dependence. Conversion probability alone does not answer whether going for it maximizes win probability.
