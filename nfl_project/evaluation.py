"""Reproducible game-level test splitting and cross-validation."""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def project_test_game_ids() -> list[str]:
    """Return the project's reserved final-test game IDs."""
    return json.loads(Path(__file__).with_name("test_games_2016_2025.json").read_text())


def _game_seasons(data):
    """Validate game keys and return one season per game."""
    missing = sorted({"game_id", "season"} - set(data.columns))
    if missing:
        raise ValueError(f"Missing evaluation columns: {', '.join(missing)}")
    if data.empty or data[["game_id", "season"]].isna().any().any():
        raise ValueError("Provide nonempty data with nonmissing game_id and season.")
    games = data[["game_id", "season"]].drop_duplicates()
    if games["game_id"].duplicated().any():
        raise ValueError("Each game_id must belong to exactly one season.")
    return games.sort_values(["season", "game_id"]).reset_index(drop=True)


def split_development_test(
    data: pd.DataFrame, *, test_size: float = 0.2, random_seed: int = 42,
    test_game_ids: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (development, test), stratifying whole games by season.

    test_size is a fraction of games, so play counts are approximate. Preserve
    input row order/index and return copies. Explicit test_game_ids override
    sampling. No separate validation partition.
    """
    games = _game_seasons(data)
    if test_game_ids is not None:
        if isinstance(test_game_ids, (str, bytes)) or not test_game_ids:
            raise ValueError("Provide a nonempty list of final-test game IDs.")
        if pd.Index(test_game_ids).hasnans:
            raise ValueError("Final-test game IDs cannot be missing.")
        is_test = data["game_id"].isin(test_game_ids)
        if not is_test.any() or is_test.all():
            raise ValueError("Reserved game IDs must produce nonempty development and test sets.")
        return data.loc[~is_test].copy(), data.loc[is_test].copy()
    if isinstance(test_size, bool) or not 0 < test_size < 1:
        raise ValueError("test_size must be a fraction strictly between 0 and 1.")
    _, test_games = train_test_split(
        games, test_size=test_size, random_state=random_seed, stratify=games["season"],
    )
    is_test = data["game_id"].isin(test_games["game_id"])
    return data.loc[~is_test].copy(), data.loc[is_test].copy()


def make_cv_folds(
    development: pd.DataFrame, *, n_splits: int = 5, random_seed: int = 42,
) -> list:
    """Return positional (fit, holdout) indices for game-grouped CV.

    Approximately balance converted labels. Each development play is held out
    once; games never span fit/holdout within a fold. Fit preprocessing and ID
    encoders separately on each fit partition. Seed assumes identical row order.
    """
    games = _game_seasons(development)
    if type(n_splits) is not int or n_splits < 2 or len(games) < n_splits:
        raise ValueError("n_splits must be at least 2 and no greater than the number of games.")
    if "converted" not in development or not development["converted"].isin([0, 1]).all():
        raise ValueError("CV requires a nonmissing binary converted column.")
    class_games = development.groupby("converted")["game_id"].nunique()
    if len(class_games) != 2 or class_games.min() < n_splits:
        raise ValueError("Each outcome must occur in at least n_splits distinct games.")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    folds = list(splitter.split(
        development, development["converted"], groups=development["game_id"],
    ))
    if any(development.iloc[holdout]["converted"].nunique() < 2 for _, holdout in folds):
        raise ValueError("A CV holdout lacks an outcome class; reduce n_splits.")
    return folds
