# Predicting 4th Down Conversion Probability in the NFL

A DATASCI 207 project exploring how machine learning can help inform NFL fourth-down decisions.

We plan to predict the probability of a successful fourth-down conversion using information available before the snap, such as yards to go, field position, time remaining, score, and team information. We will also explore how these predictions can inform decisions that maximize win probability.

## Data

NFL play-by-play data from nflverse, accessed through the Python package `nflreadpy`. Our analysis will focus on fourth-down plays where the offense attempted to convert.

## Team

- Logan Calder
- Jordan Rivera
- Emily Silvershein
- Ariel Gholar

## Proposal

See the [project proposal](Project%20Proposal.pdf) for more details.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the repository folder:

```bash
uv sync
uv run jupyter lab
```

The project uses Python 3.12. `uv sync` installs the Python version and dependencies as needed into a local `.venv` environment.

In VS Code, select the project's `.venv` as the notebook kernel.

Shared code lives in the root-level `nfl_project/` package. `uv sync` installs it in editable mode, so changes to its Python files are available without reinstalling. Restart the notebook kernel or reload the module to pick up changes to code already imported.

| Module | Responsibility |
|---|---|
| `data.py` | Load datasets and run the processing pipeline; re-export notebook helpers |
| `evaluation.py` | Reserve final test games and build shared game-grouped CV folds |
| `features.py` | Feature lists, situation indicators, game/drive histories, and season performance |
| `identities.py` | Join on-field QB identity and encode team-year/QB-year IDs |
| `preprocessing.py` | Build training-fitted imputation, scaling, and one-hot encoding |

Existing notebook imports from `nfl_project.data` remain supported through
re-exports. The processing order is full-play histories, fourth-down filtering,
situation features, optional QB identity join, then season-performance features.

## Loading data

The project uses `PROJECT_SEASONS` (2016–2025): 484,254 raw plays and 6,942
eligible attempts. The reserved game assignment yields 5,533 development attempts
and 1,409 final-test attempts. `nfl_project/test_games_2016_2025.json` defines the
508 reserved test games used by every active notebook.

From a notebook using the project environment:

```python
from nfl_project.data import FEATURE_COLUMNS, load_data, process_4th_down_data

raw_data = load_data(seasons=[2022, 2023, 2024])
attempts = process_4th_down_data(raw_data)
X = attempts[FEATURE_COLUMNS]  # EDA candidates; refine through model comparisons
y = attempts["converted"]
```

`process_4th_down_data` keeps fourth-down run/pass attempts without penalties and with clear outcomes. It retains original columns and adds the `converted` target plus engineered features. Use `FEATURE_COLUMNS` to select pre-snap model inputs.

Pass **full game play-by-play** to this function: history features are computed
before filtering to fourth downs. The eight history predictors are:

| Feature | Information available before the current snap |
|---|---|
| `offense_game_yards_per_play` | Offense's average yards gained on earlier eligible plays in this game |
| `offense_game_epa_per_play` | Offense's average EPA on earlier eligible plays in this game |
| `drive_yards_per_play` | Average yards gained on earlier eligible plays in this drive |
| `drive_epa_per_play` | Average EPA on earlier eligible plays in this drive |
| `drive_prior_plays` | Number of earlier eligible plays in this drive (excludes the current play) |
| `previous_drive_yards_per_play` | Average yards gained on the offense's previous completed drive |
| `previous_drive_epa_per_play` | Average EPA on the offense's previous completed drive |
| `previous_drive_plays` | Number of eligible plays on the offense's previous completed drive |

Eligible history plays are penalty-free runs/passes, excluding kneels and spikes.
Histories follow numeric `play_id` order within each game, reset by offense and
game, and additionally by drive for drive features. Output retains input row
order. Missing metric values are excluded from that metric's average; averages
are missing when no earlier values exist. Current-drive counts start at zero.
Previous-drive features refer to the same offense's last completed drive in the
same game, not the opponent's intervening possession. They stay constant during
the current drive and are missing on the offense's first drive. A previous drive
with no eligible plays has a play count of zero and missing averages; it is not
skipped in favor of an older drive.
Missing grouping keys produce missing histories. The preprocessor imputes missing
features using training data only. Current-play yards/EPA and final drive summary
columns are not predictors. Historical EPA uses the values supplied by nflverse.

Existing fourth-down-only caches must be rebuilt from full play-by-play to gain
these features. Notebooks using `FEATURE_COLUMNS` include them automatically on
rerun; Ariel's explicitly selected five-feature list does not.

### Season-to-date performance

`process_4th_down_data` also adds nine numeric features using only games on
earlier dates in the same NFL season (regular season and playoffs):

| Group | Features |
|---|---|
| QB | `qb_season_epa_per_dropback`, `qb_season_cpoe`, `qb_season_dropbacks` |
| Offense | `offense_season_yards_per_play`, `offense_season_epa_per_play`, `offense_season_plays` |
| Defense | `defense_season_yards_allowed_per_play`, `defense_season_epa_allowed_per_play`, `defense_season_plays` |

Supply full season play-by-play, not just fourth-down examples. Summaries are
computed on small entity/date tables and attached to the filtered attempts.
All use penalty-free runs/passes excluding kneels/spikes. QB history is limited
to dropbacks, including sacks and scrambles; historical scrambles are attributed
to the rusher, other dropbacks to the passer. QB EPA uses `qb_epa`; CPOE averages
nonmissing `cpoe` values. Each average weights individual plays equally, not games.
Defensive values measure what opponents gained, so lower is better.

Season features stay constant during a game and reset each NFL season. No prior
games means zero counts and missing averages. Missing QB identity produces
missing QB counts/averages; team features still work without participation.
Existing play-by-play supplies all performance measures. Participation identifies
the current on-field QB; no new performance dataset is needed. For an existing
processed table with QB identity, use `attach_season_performance(attempts, raw)`.

### Player participation data

```python
from nfl_project.data import load_participation_data

participation = load_participation_data(seasons=[2022, 2023, 2024])
```

This returns a pandas DataFrame with the source columns, including
`offense_players` and `defense_players` for on-field player embeddings. Join using
participation's `nflverse_game_id` and `play_id` against play-by-play's `game_id`
and `play_id`. Check join uniqueness and player coverage before modeling. Data
covers the project seasons; audit missing or ambiguous lineups before modeling.
Publication timing and the latest supported season are handled by nflreadpy. Post-snap fields such as `time_to_throw` are not inputs
for predicting the same play. ID encoding, lineup pooling, and embedding layers
are separate modeling steps; loading participation does not add them automatically.
`process_4th_down_data(raw, participation=participation, players=players)` optionally
attaches QB identity after computing histories and filtering attempts. The join
uses only model-example keys and lineup fields, then parses the matched lineups;
it never explodes the full play-by-play table by player. Alternatively, call
`attach_qb_identity(attempts, participation, players)` on existing processed data.
Load the optional metadata once with `load_player_data()`; it supplies positions
for older participation rows without `offense_positions`.

The join preserves examples and adds `qb_player_id` (GSIS ID) and
`qb_identity_status`. It identifies a QB only when exactly one QB is present on
the offensive lineup. Missing participation, incomplete positions, no QB, or
multiple QBs leave the identity missing and record the reason. It never uses the
current play's passer or rusher as a substitute. Check status counts by season
before training. Participation's own position labels take precedence; player
metadata is a fallback and may reflect a different point in a player's career.

## Splitting and preprocessing

Use `split_development_test` with `project_test_game_ids()` to reserve the
project's final test games. The assignment contains approximately 20% of games,
stratified by season. Play counts will be approximately 80/20.
There is **no separate validation set**. `make_cv_folds` returns five shuffled,
game-grouped folds on development data, approximately balancing conversion
outcomes. Every development play is held out once; games stay intact in every
split. Reuse identical folds across experiments and compare mean CV log loss.

`make_preprocessor` imputes missing values, standardizes numeric features, leaves
binary indicators as 0/1, and one-hot encodes categories. Put it inside a pipeline
so it is fitted separately on each CV training fold.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from nfl_project.data import make_preprocessor, split_development_test, make_cv_folds, project_test_game_ids

development, test = split_development_test(attempts, test_game_ids=project_test_game_ids())
folds = make_cv_folds(development)
model = Pipeline([
    ("preprocess", make_preprocessor()),
    ("classifier", LogisticRegression(max_iter=1000)),
])
scores = cross_validate(
    model, development[FEATURE_COLUMNS], development[TARGET_COLUMN],
    cv=folds, scoring="neg_log_loss",
)
print("CV log loss:", -scores["test_score"].mean())
# Fit the selected pipeline on all development data before final test scoring.
```

Use `make_preprocessor(scale_numeric=False)` for tree models.
Fit embedding ID encoders separately inside each CV training fold as well.
Jordan's and Logan's EDA use the full development pool, excluding test games. Earlier-game and season
features use previously observed plays/games regardless of fold membership,
representing historical information available at prediction time. This design
evaluates new games within represented seasons, not forecasting unseen seasons.
Fold score variation is descriptive, not automatically a confidence interval.

The original split helpers remain for compatibility with historical notebooks.
`03_emily_baseline.ipynb` now uses the shared game-grouped CV workflow and loads
participation for QB features. It retains fixed-setting sklearn logistic
regression, random forest, and gradient boosting alongside a constant benchmark.

`notebooks/05_emily_final_models.ipynb` contains Emily's final model comparisons. It uses the shared 45-feature pipeline, game-grouped CV, fold-fitted
preprocessing, TensorFlow LR tuning, random-forest tuning, and a distance-only
comparison. It uses a fixed epoch budget for TensorFlow fits.
Run all cells with `EMILY_FAST` unset for full experiments; `EMILY_FAST=1` is only
an execution check and writes to a temporary directory. Full results export to
`reports/emily_final/`; final test scoring is excluded.

### Team-year and QB-year IDs for neural-network embeddings

`posteam` and `defteam` already identify the offensive and defensive teams.
`TeamIdEncoder` encodes `(season, team)` into separate integer inputs for a neural
network. `QBIdEncoder` encodes `(season, qb_player_id)`. A different NFL season
gets a different ID; a QB changing teams within a season keeps the same QB ID.

```python
from nfl_project.data import (
    TeamIdEncoder, QBIdEncoder, load_participation_data, load_player_data,
)

# Prepare identities once before splitting, without learning category mappings.
participation = load_participation_data(list(range(2016, 2026)))
players = load_player_data()
attempts = process_4th_down_data(raw_data, participation=participation, players=players)
print(attempts.groupby("season")["qb_identity_status"].value_counts())

# After constructing a CV fold's train/held_out frames from attempts:
team_encoder = TeamIdEncoder()
train_team_ids = team_encoder.fit_transform(train)
held_out_team_ids = team_encoder.transform(held_out)
# Columns: offense_id, defense_id (int32)
team_embedding_input_dim = team_encoder.vocabulary_size_

qb_encoder = QBIdEncoder()
train_qb_ids = qb_encoder.fit_transform(train)
held_out_qb_ids = qb_encoder.transform(held_out)
# Column: qb_id (int32)
qb_embedding_input_dim = qb_encoder.vocabulary_size_
```

Fit a fresh encoder on each CV training fold and reuse it for that fold's held-out
data. Both roles share the same team-season-to-ID mapping. ID 0 represents missing
or unseen identity-season pairs, including an unseen season. Team labels are
stripped and uppercased, with relocation aliases left distinct. Both encoders
require a `season` column. Save the fitted encoders with the model so future
inputs use the same mappings. The learned embedding layers belong in the NN model code; offense
and defense can use separate embedding layers despite sharing integer IDs.

IDs are returned separately and are not added to `FEATURE_COLUMNS`, scaled, or
one-hot encoded by `make_preprocessor`. Existing models still use the original
team labels. For the NN experiment, choose the other inputs separately to avoid
also feeding one-hot team labels. Reserving ID 0 does not itself train a useful
unknown-team embedding; the model code must handle that fallback explicitly.

Field definitions: [nflverse play-by-play dictionary](https://nflreadr.nflverse.com/articles/dictionary_pbp.html).

Work in progress.

## Logan's EDA

`notebooks/02_logan_eda.ipynb` is owned by Logan Calder. It reuses the shared data pipeline, audits filtering and training-feature quality, and exports four labeled figures plus summary tables and milestone evidence to `reports/logan_eda/`.

Run all cells in order from the project root or `notebooks/` using the project environment. Cells have explicit numbering beginning at 1. The first run downloads 2016–2025 play-by-play data and caches it under the ignored `data/logan_eda/` folder. The cache metadata records the source download time; remove the cached parquet explicitly if a fresh source snapshot is desired.

The notebook uses all development games for feature/target exploration and excludes reserved test games. Validation uses shared five-fold game-grouped CV. The exported `run_metadata.json` records the package versions used for the saved results. No model has been fitted in this notebook.

## Logan's current evaluation

`notebooks/05_logan_evaluation.ipynb` now uses `split_development_test` and
`make_cv_folds` with the shared seed 42. Outputs are in `reports/logan_shared_cv/`.
It verifies Ariel's OOF keys, targets, fold-specific base rates, and independently
reproduces the core logistic reference. It reports both mean fold and pooled OOF
metrics; nested calibration fits only within each outer training fold. Subgroup
diagnostics cover the imported candidates; permutation and recalibration concern
the core logistic reference only. No final test scores are computed.

`02_logan_eda.ipynb` describes the full development pool.
`reports/logan_final/` contains the separate chronological evaluation artifacts.
See `reports/logan_shared_cv/report_critical_updates.md` for short replacement
passages for the report. Run all cells using the project environment. The raw
play-by-play cache is optional; absent it, the notebook downloads full seasons.
