"""Data loading, processing orchestration, and splits.

Feature/identity/preprocessing imports remain available here for notebooks.
"""

import nflreadpy as nfl
import pandas as pd
from sklearn.model_selection import train_test_split

from .evaluation import make_cv_folds, project_test_game_ids, split_development_test
from .features import (
    FEATURE_COLUMNS, HISTORY_FEATURE_COLUMNS, NUMERIC_COLUMNS,
    SEASON_FEATURE_COLUMNS, TARGET_COLUMN,
    _history_features, add_situation_features, attach_season_performance,
)
from .identities import QBIdEncoder, TeamIdEncoder, attach_qb_identity
from .preprocessing import make_preprocessor

PROJECT_SEASONS = tuple(range(2016, 2026))

# Public API, including compatibility exports used by notebooks and callers.
__all__ = [
    "FEATURE_COLUMNS", "HISTORY_FEATURE_COLUMNS", "NUMERIC_COLUMNS",
    "SEASON_FEATURE_COLUMNS", "TARGET_COLUMN",
    "QBIdEncoder", "TeamIdEncoder", "attach_qb_identity",
    "attach_season_performance", "make_preprocessor",
    "load_data", "load_participation_data", "load_player_data",
    "process_4th_down_data", "split_data", "split_data_chronological",
    "split_development_test", "make_cv_folds",
    "PROJECT_SEASONS", "project_test_game_ids",
]


def load_data(seasons: int | list[int]) -> pd.DataFrame:
    """Load explicit NFL seasons from nflverse as a pandas DataFrame.

    nflreadpy handles downloading and its own caching. The first call requires
    internet access. Pass a year or a nonempty list of years (1999 onward).
    Returns all plays and columns, leaving filtering to process_4th_down_data().
    """
    if isinstance(seasons, int) and not isinstance(seasons, bool):
        seasons = [seasons]
    if not isinstance(seasons, list) or not seasons:
        raise ValueError("Provide a season year or a nonempty list of years.")
    if any(type(year) is not int or year < 1999 for year in seasons):
        raise ValueError("Seasons must be integer years from 1999 onward.")

    raw = nfl.load_pbp(sorted(set(seasons)))
    return raw.to_pandas()


def load_participation_data(seasons: int | list[int]) -> pd.DataFrame:
    """Load participation for explicit seasons (2016+) as pandas data.

    nflreadpy handles caching and the latest supported season. Join via
    nflverse_game_id/play_id; post-snap fields are not model predictors.
    """
    if isinstance(seasons, int) and not isinstance(seasons, bool):
        seasons = [seasons]
    if not isinstance(seasons, list) or not seasons:
        raise ValueError("Provide a season year or a nonempty list of years.")
    if any(type(year) is not int or year < 2016 for year in seasons):
        raise ValueError("Participation seasons must be integer years from 2016 onward.")

    participation = nfl.load_participation(sorted(set(seasons)))
    return participation.to_pandas()


def load_player_data() -> pd.DataFrame:
    """Load player IDs and positions for participation files without positions."""
    return nfl.load_players().to_pandas()


def process_4th_down_data(
    raw_data: pd.DataFrame, *, participation: pd.DataFrame | None = None,
    players: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Filter fourth-down run/pass attempts and add pre-snap features/converted.

    Requires full game play-by-play for histories, which exclude the current
    play. Keeps penalty-free attempts with exactly one recorded outcome.
    Adds season performance from previously completed games. Optional
    participation/player data identifies the QB before attaching his history.
    Returns a copy retaining source columns, without scaling or encoding.
    """
    if players is not None and participation is None:
        raise ValueError("Player metadata requires participation data.")
    # Check the columns needed for filtering, labeling, and feature engineering.
    required = [
        "down", "play_type", "penalty", "fourth_down_converted", "fourth_down_failed",
        "yardline_100", "ydstogo", "qtr", "half_seconds_remaining",
        "game_seconds_remaining", "score_differential", "goal_to_go",
        "posteam_timeouts_remaining", "defteam_timeouts_remaining",
        "game_id", "play_id", "posteam", "drive", "yards_gained", "epa", "surface",
    ]
    missing = sorted(set(required) - set(raw_data.columns))
    if missing:
        raise ValueError(f"Missing required play-by-play columns: {', '.join(missing)}")

    # Positional indexing also supports inputs with repeated DataFrame indices.
    raw_data = raw_data.reset_index(drop=True)
    history = _history_features(raw_data)

    # Keep outcomes where exactly one of the success/failure flags is 1.
    success = raw_data["fourth_down_converted"]
    failure = raw_data["fourth_down_failed"]
    valid_outcome = success.isin([0, 1]) & failure.isin([0, 1]) & (success + failure).eq(1)
    # Select fourth-down runs and passes, excluding all flagged penalty plays.
    attempts = (
        raw_data["down"].eq(4)
        & raw_data["play_type"].isin(["run", "pass"])
        & raw_data["penalty"].eq(0)
        & valid_outcome
    )
    # Keep every column without modifying the original data.
    processed = raw_data.loc[attempts].copy()
    # Use the success flag as the binary target, replacing any existing label.
    processed[TARGET_COLUMN] = success.loc[attempts].astype("int8")
    processed[HISTORY_FEATURE_COLUMNS] = history.loc[attempts]

    processed = add_situation_features(processed)

    processed = processed.reset_index(drop=True)
    if participation is not None:
        processed = attach_qb_identity(processed, participation, players)
    return attach_season_performance(processed, raw_data)


def split_data(
    data: pd.DataFrame, random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Legacy 60/20/20 play split; use split_development_test/make_cv_folds instead.

    Stratifies by season in both split steps. The seed reproduces splits for
    identical input row order. Keeps all columns and original indices; returns
    independent copies. Each season needs enough rows for both stratified splits.
    This is a random play-level split, so plays from one game can cross partitions.
    """
    if "season" not in data.columns:
        raise ValueError("A season column is required to stratify the splits.")
    if data.empty or data["season"].isna().any():
        raise ValueError("Provide nonempty data with no missing season values.")

    # Reserve 40% for the equally sized test and validation partitions.
    train, held_out = train_test_split(
        data, test_size=0.4, random_state=random_seed, stratify=data["season"],
    )
    test, validation = train_test_split(
        held_out, test_size=0.5, random_state=random_seed,
        stratify=held_out["season"],
    )
    return train.copy(), test.copy(), validation.copy()


def split_data_chronological(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Legacy chronological split retained for the original modeling notebooks.

    Training: 2016–2022
    Validation: 2023
    Test: 2024–2025

    Returns (train, test, validation), matching split_data().
    """
    train = data[data["season"].between(2016, 2022)].copy()
    validation = data[data["season"] == 2023].copy()
    test = data[data["season"].between(2024, 2025)].copy()

    return train, test, validation
