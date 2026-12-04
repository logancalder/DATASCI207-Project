"""Model feature definitions and pre-snap situation/history calculations."""

import numpy as np
import pandas as pd


# Columns for inspection and splits; season is also a candidate era predictor
ID_COLUMNS = ["season", "game_id", "play_id"]

# Computed from full play-by-play, using only plays before the current snap.
HISTORY_FEATURE_COLUMNS = [
    "offense_game_yards_per_play",
    "offense_game_epa_per_play",
    "drive_yards_per_play",
    "drive_epa_per_play",
    "drive_prior_plays",
    "previous_drive_yards_per_play",
    "previous_drive_epa_per_play",
    "previous_drive_plays",
]

SEASON_FEATURE_COLUMNS = [
    "qb_season_epa_per_dropback",
    "qb_season_cpoe",
    "qb_season_dropbacks",
    "offense_season_yards_per_play",
    "offense_season_epa_per_play",
    "offense_season_plays",
    "defense_season_yards_allowed_per_play",
    "defense_season_epa_allowed_per_play",
    "defense_season_plays",
]

# Current list of feature columns for modeling; includes engineered features
FEATURE_COLUMNS = [
    "ydstogo",
    "yardline_100",
    "goal_to_go",
    "qtr",
    "game_seconds_remaining",
    "half_seconds_remaining",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "score_differential",
    "posteam",
    "defteam",
    "posteam_type",
    "roof",
    "surface",
    "temp",
    "wind",
    "week",
    "season_type",
    "season",
    # Feature engineered by process_4th_down_data():
    "red_zone",
    "short_yardage",
    "end_of_half",
    "late_game_deficit",
    "overtime",
    "log_ydstogo",
    "distance_x_goal_to_go",
    "distance_x_red_zone",
    "timeout_advantage",
] + HISTORY_FEATURE_COLUMNS + SEASON_FEATURE_COLUMNS
TARGET_COLUMN = "converted"

# Feature groups for scaling and encoding, based on meaning rather than dtype.
BINARY_COLUMNS = [
    "goal_to_go", "red_zone", "short_yardage", "end_of_half",
    "late_game_deficit", "overtime",
]
CATEGORICAL_COLUMNS = [
    "posteam", "defteam", "posteam_type", "roof", "surface", "season_type",
]
NUMERIC_COLUMNS = [
    column for column in FEATURE_COLUMNS
    if column not in BINARY_COLUMNS + CATEGORICAL_COLUMNS
]


def _eligible_offense_plays(data):
    """Select penalty-free run/pass plays, excluding kneels and spikes."""
    eligible = (data["play_type"].isin(["run", "pass"]) & data["penalty"].eq(0)).fillna(False)
    for flag in ["qb_kneel", "qb_spike"]:
        if flag in data:
            eligible &= ~data[flag].eq(1).fillna(False)
    return eligible


def _attach_season_summary(source, targets, entity, metrics, outputs):
    """Aggregate per entity/day, then attach totals from strictly earlier dates."""
    source = source.assign(_entity=source[entity].astype("string").str.strip().replace("", pd.NA))
    daily = source.groupby(["season", "_entity", "game_date"], sort=False).agg(
        _plays=(entity, "size"),
        _first_sum=(metrics[0], "sum"), _first_count=(metrics[0], "count"),
        _second_sum=(metrics[1], "sum"), _second_count=(metrics[1], "count"),
    ).reset_index().sort_values("game_date")
    totals = ["_plays", "_first_sum", "_first_count", "_second_sum", "_second_count"]
    daily[totals] = daily.groupby(["season", "_entity"], sort=False)[totals].cumsum()
    queries = targets[["season", "game_date", entity]].reset_index(drop=True).assign(
        _entity=targets[entity].astype("string").reset_index(drop=True).str.strip().replace("", pd.NA),
        _row=np.arange(len(targets)),
    ).drop(columns=entity)
    matched = pd.merge_asof(
        queries.sort_values("game_date"), daily,
        on="game_date", by=["season", "_entity"],
        direction="backward", allow_exact_matches=False,
    ).sort_values("_row")
    result = pd.DataFrame(index=pd.RangeIndex(len(targets)))
    result[outputs[0]] = (matched["_first_sum"] / matched["_first_count"].replace(0, np.nan)).to_numpy()
    result[outputs[1]] = (matched["_second_sum"] / matched["_second_count"].replace(0, np.nan)).to_numpy()
    counts = matched["_plays"].fillna(0).where(matched["_entity"].notna())
    result[outputs[2]] = pd.array(counts, dtype="Int64")
    return result


def attach_season_performance(attempts: pd.DataFrame, raw_data: pd.DataFrame) -> pd.DataFrame:
    """Add season-to-date QB/offense/defense performance from prior games only.

    Requires full season play-by-play, including regular season and playoffs.
    Use penalty-free runs/passes; QB dropbacks include sacks and scrambles.
    Missing metrics are excluded from their averages. First-game counts are 0;
    unknown QB counts and averages are missing. Defense metrics are allowed EPA
    and yards, so lower is better. No current-game outcomes enter these features.
    """
    required = {
        "season", "game_id", "game_date", "posteam", "defteam", "play_type",
        "penalty", "yards_gained", "epa", "qb_dropback", "qb_scramble",
        "passer_player_id", "rusher_player_id", "qb_epa", "cpoe",
    }
    missing = sorted(required - set(raw_data.columns))
    if missing:
        raise ValueError(f"Missing season-performance columns: {', '.join(missing)}")
    missing = sorted({"season", "game_date", "posteam", "defteam"} - set(attempts.columns))
    if missing:
        raise ValueError(f"Missing season-performance inputs: {', '.join(missing)}")

    source = raw_data.loc[_eligible_offense_plays(raw_data), sorted(required)].copy()
    targets = attempts.reset_index(drop=True).copy()
    if "qb_player_id" not in targets:
        targets["qb_player_id"] = pd.Series(pd.NA, index=targets.index, dtype="string")
    for frame in [source, targets]:
        frame["game_date"] = (
            pd.to_datetime(frame["game_date"], errors="raise").dt.normalize().astype("datetime64[ns]")
        )
        if frame[["season", "game_date"]].isna().any().any():
            raise ValueError("Season performance requires nonmissing season and game_date.")
        seasons = pd.to_numeric(frame["season"], errors="raise")
        if ((seasons % 1 != 0) | (seasons < 1999)).any():
            raise ValueError("Season performance requires integer NFL season years.")
        frame["season"] = seasons.astype("int64")

    source["qb_player_id"] = source["passer_player_id"].where(
        ~source["qb_scramble"].eq(1), source["rusher_player_id"],
    )
    qb_source = source.loc[source["qb_dropback"].eq(1)]
    groups = [
        (qb_source, "qb_player_id", ["qb_epa", "cpoe"], SEASON_FEATURE_COLUMNS[:3]),
        (source, "posteam", ["yards_gained", "epa"], SEASON_FEATURE_COLUMNS[3:6]),
        (source, "defteam", ["yards_gained", "epa"], SEASON_FEATURE_COLUMNS[6:]),
    ]
    result = attempts.copy()
    for history, entity, metrics, outputs in groups:
        features = _attach_season_summary(history, targets, entity, metrics, outputs)
        for column in outputs:
            result[column] = features[column].array
    return result


def _history_features(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Summarize prior penalty-free runs/passes, excluding kneels and spikes.

    Order by play_id within game; restore input order. Histories reset by offense
    and game, and by drive where applicable. Previous drive means the offense's
    last completed drive. Missing metrics are excluded from averages; absent
    histories have missing averages, zero current-drive counts, and missing
    previous-drive counts. Missing group keys produce missing features.
    """
    history = raw_data[[
        "game_id", "play_id", "posteam", "drive", "play_type", "penalty",
        "yards_gained", "epa",
    ]].reset_index(drop=True).copy()
    history["play_id"] = pd.to_numeric(history["play_id"], errors="raise")
    if history[["game_id", "play_id"]].isna().any().any():
        raise ValueError("History features require nonmissing game_id and play_id.")
    if history.duplicated(["game_id", "play_id"]).any():
        raise ValueError("History features require unique game_id/play_id pairs.")
    history = history.sort_values(["game_id", "play_id"])
    eligible = _eligible_offense_plays(raw_data.reset_index(drop=True)).reindex(history.index)

    result = pd.DataFrame(index=history.index)
    for prefix, names in [
        ("offense_game", ["game_id", "posteam"]),
        ("drive", ["game_id", "posteam", "drive"]),
    ]:
        keys = [history[name] for name in names]

        def prior_sum(values):
            # Shift before accumulation: the current outcome never enters its features.
            prior = values.groupby(keys, sort=False).shift(fill_value=0)
            return prior.groupby(keys, sort=False).cumsum()

        plays = prior_sum(eligible.astype(int))
        for metric, label in [("yards_gained", "yards"), ("epa", "epa")]:
            values = history[metric].where(eligible)
            total = prior_sum(values.fillna(0))
            count = prior_sum(values.notna().astype(int))
            result[f"{prefix}_{label}_per_play"] = total / count.replace(0, np.nan)
        if prefix == "drive":
            result["drive_prior_plays"] = plays

    # Summarize every drive, including drives with no eligible plays, then shift
    # by one offensive possession. Never attach a drive's final stats to itself.
    drive_keys = ["game_id", "posteam", "drive"]
    drives = history.assign(
        eligible_plays=eligible.astype(int),
        eligible_yards=history["yards_gained"].where(eligible),
        eligible_epa=history["epa"].where(eligible),
    ).groupby(drive_keys, sort=False).agg(
        first_play_id=("play_id", "min"),
        last_play_id=("play_id", "max"),
        previous_drive_yards_per_play=("eligible_yards", "mean"),
        previous_drive_epa_per_play=("eligible_epa", "mean"),
        previous_drive_plays=("eligible_plays", "sum"),
    ).sort_values("first_play_id", kind="stable")
    previous_columns = [
        "previous_drive_yards_per_play", "previous_drive_epa_per_play",
        "previous_drive_plays",
    ]
    previous = drives.groupby(level=["game_id", "posteam"], sort=False)[
        previous_columns + ["last_play_id"]
    ].shift()
    # Malformed/interleaved drive IDs must not expose a still-future result.
    completed = previous["last_play_id"].lt(drives["first_play_id"])
    previous = previous[previous_columns].where(completed, axis=0)
    attached = history[drive_keys].join(previous, on=drive_keys)
    result[previous_columns] = attached[previous_columns]

    result = result.reindex(pd.RangeIndex(len(raw_data)))[HISTORY_FEATURE_COLUMNS].astype(float)
    for column in ["drive_prior_plays", "previous_drive_plays"]:
        result[column] = result[column].astype("Int64")
    return result


def add_situation_features(attempts: pd.DataFrame) -> pd.DataFrame:
    """Add situation indicators and interactions without changing the input."""
    processed = attempts.copy()
    # Nullable numeric values preserve missing inputs in derived features.
    situation = processed[[
        "yardline_100", "ydstogo", "qtr", "half_seconds_remaining",
        "game_seconds_remaining", "score_differential", "goal_to_go",
        "posteam_timeouts_remaining", "defteam_timeouts_remaining",
    ]].astype("Float64")

    # Indicators for red zone and short yardage
    processed["red_zone"] = situation["yardline_100"].between(0, 20).astype("Int64")
    processed["short_yardage"] = situation["ydstogo"].between(0, 2).astype("Int64")

    # Indicator for final two minutes of a regulation half
    processed["end_of_half"] = (
        (situation["qtr"].eq(2) | situation["qtr"].eq(4))
        & situation["half_seconds_remaining"].between(0, 120)
    ).astype("Int64")

    # Indicator for trailing in the final five minutes of the fourth quarter
    processed["late_game_deficit"] = (
        situation["qtr"].eq(4)
        & situation["game_seconds_remaining"].between(0, 300)
        & situation["score_differential"].lt(0)
    ).astype("Int64")
    processed["overtime"] = situation["qtr"].ge(5).astype("Int64")

    # Nonlinear distance, interactions, and relative timeout availability
    processed["log_ydstogo"] = np.log1p(situation["ydstogo"])
    processed["distance_x_goal_to_go"] = situation["ydstogo"] * situation["goal_to_go"]
    processed["distance_x_red_zone"] = situation["ydstogo"] * processed["red_zone"]
    processed["timeout_advantage"] = (
        situation["posteam_timeouts_remaining"] - situation["defteam_timeouts_remaining"]
    )

    # Normalize whitespace and empty surface labels.
    processed["surface"] = (
        processed["surface"].astype("string").str.strip().replace("", pd.NA)
    )
    return processed
