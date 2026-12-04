"""On-field QB identification and season-specific embedding input encoders."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _entity_year_keys(data, column, *, uppercase=False):
    """Return (season, label) keys; missing identities remain unknown."""
    missing = sorted({"season", column} - set(data.columns))
    if missing:
        raise ValueError(f"Missing identity columns: {', '.join(missing)}")
    seasons = pd.to_numeric(data["season"], errors="raise")
    known_seasons = seasons.dropna()
    if ((known_seasons % 1 != 0) | (known_seasons < 1999)).any():
        raise ValueError("Seasons must be integer NFL season years from 1999 onward.")
    labels = data[column].astype("string").str.strip().replace("", pd.NA)
    if uppercase:
        labels = labels.str.upper()
    return pd.Series([
        (int(season), label) if pd.notna(season) and pd.notna(label) else None
        for season, label in zip(seasons, labels)
    ], index=data.index, dtype=object)


class TeamIdEncoder(TransformerMixin, BaseEstimator):
    """Encode team-seasons as int32 offense_id/defense_id with a shared mapping.

    Fit on training folds only. ID 0 means missing/unseen; vocabulary_size_
    includes it. Labels are stripped/uppercased; relocation aliases stay distinct.
    """

    @staticmethod
    def _team_labels(data):
        return pd.DataFrame({
            column: _entity_year_keys(data, column, uppercase=True)
            for column in ["posteam", "defteam"]
        }, index=data.index)

    def fit(self, X, y=None):
        labels = self._team_labels(X)
        teams = sorted(pd.concat([labels["posteam"], labels["defteam"]]).dropna().unique())
        self.team_to_id_ = {team: index + 1 for index, team in enumerate(teams)}
        self.vocabulary_size_ = len(teams) + 1
        return self

    def transform(self, X):
        check_is_fitted(self, "team_to_id_")
        labels = self._team_labels(X)
        return pd.DataFrame({
            "offense_id": labels["posteam"].map(self.team_to_id_).fillna(0).astype("int32"),
            "defense_id": labels["defteam"].map(self.team_to_id_).fillna(0).astype("int32"),
        }, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array(["offense_id", "defense_id"], dtype=object)


class QBIdEncoder(TransformerMixin, BaseEstimator):
    """Encode QB-seasons as int32 qb_id; team changes do not change the ID.

    Fit on training folds only. ID 0 means missing/unseen; vocabulary_size_
    includes it. Embedding weights are learned separately in the NN.
    """

    def fit(self, X, y=None):
        keys = _entity_year_keys(X, "qb_player_id")
        self.qb_to_id_ = {key: i + 1 for i, key in enumerate(sorted(keys.dropna().unique()))}
        self.vocabulary_size_ = len(self.qb_to_id_) + 1
        return self

    def transform(self, X):
        check_is_fitted(self, "qb_to_id_")
        keys = _entity_year_keys(X, "qb_player_id")
        return pd.DataFrame({
            "qb_id": keys.map(self.qb_to_id_).fillna(0).astype("int32"),
        }, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array(["qb_id"], dtype=object)


def attach_qb_identity(
    attempts: pd.DataFrame, participation: pd.DataFrame,
    players: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add qb_player_id and qb_identity_status to filtered attempts.

    Left-join game/play keys and parse only matched lineups, preserving rows and
    index. Participation positions take precedence over optional player metadata
    (gsis_id/position). Missing or ambiguous QBs stay unknown; never use the
    current play's passer/rusher. Duplicate participation keys raise.
    """
    required = {"game_id", "play_id"}
    missing = sorted(required - set(attempts.columns))
    if missing:
        raise ValueError(f"Missing attempt keys: {', '.join(missing)}")
    required = {"nflverse_game_id", "play_id", "offense_players"}
    missing = sorted(required - set(participation.columns))
    if missing:
        raise ValueError(f"Missing participation columns: {', '.join(missing)}")

    columns = ["nflverse_game_id", "play_id", "offense_players"]
    if "offense_positions" in participation:
        columns.append("offense_positions")
    lineups = participation[columns].rename(columns={"nflverse_game_id": "game_id"})
    # Discard unrelated participation rows before parsing any player lists.
    keys = attempts[["game_id", "play_id"]].reset_index(drop=True)
    if keys.isna().any().any():
        raise ValueError("QB joins require nonmissing game_id and play_id.")
    relevant = pd.MultiIndex.from_frame(lineups[["game_id", "play_id"]]).isin(
        pd.MultiIndex.from_frame(keys),
    )
    linked = keys.merge(
        lineups.loc[relevant], on=["game_id", "play_id"], how="left",
        sort=False, validate="many_to_one", indicator=True,
    )

    positions = {}
    if players is not None:
        missing = sorted({"gsis_id", "position"} - set(players.columns))
        if missing:
            raise ValueError(f"Missing player columns: {', '.join(missing)}")
        metadata = players[["gsis_id", "position"]].dropna(subset=["gsis_id"]).drop_duplicates()
        if metadata["gsis_id"].duplicated().any():
            raise ValueError("Player metadata has conflicting positions for a gsis_id.")
        positions = dict(zip(metadata["gsis_id"], metadata["position"]))

    def tokens(value):
        if isinstance(value, (list, tuple, np.ndarray)):
            return [str(item).strip() if pd.notna(item) else "" for item in value]
        if pd.isna(value) or not str(value).strip():
            return []
        return [item.strip() for item in str(value).split(";")]

    qb_ids, statuses = [], []
    for row in linked.to_dict("records"):
        qb, status = pd.NA, "missing_participation"
        if row["_merge"] == "both":
            ids = tokens(row["offense_players"])
            pos = tokens(row.get("offense_positions"))
            if not ids:
                status = "missing_lineup"
            elif pos and len(pos) != len(ids):
                status = "invalid_lineup"
            else:
                if not pos:
                    pos = [positions.get(player, pd.NA) for player in ids]
                incomplete = any(not player for player in ids) or any(
                    pd.isna(position) or not str(position).strip() for position in pos
                )
                if incomplete:
                    status = "unknown_position"
                else:
                    qbs = {
                        player for player, position in zip(ids, pos)
                        if str(position).strip().upper() == "QB"
                    }
                    if len(qbs) == 1:
                        qb = next(iter(qbs))
                        status = "identified"
                    else:
                        status = "multiple_qbs" if qbs else "no_qb"
        qb_ids.append(qb)
        statuses.append(status)

    result = attempts.copy()
    result["qb_player_id"] = pd.array(qb_ids, dtype="string")
    result["qb_identity_status"] = pd.array(statuses, dtype="string")
    return result
