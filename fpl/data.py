"""Turn the FPL history and current-player frames into model inputs."""
import numpy as np
import pandas as pd

ELEMENT_TYPE_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def add_season(df):
    """Season start year from the kickoff date. FPL seasons start in August."""
    ts = pd.to_datetime(df["kickoff_time"], utc=True)
    df["season"] = ts.dt.year.where(ts.dt.month >= 8, ts.dt.year - 1)
    return df


def _fixture_columns(df):
    """Player's own team and opponent. is_home is from the player's team."""
    df = df.copy()
    df["was_home"] = df["is_home"].astype(bool)
    df["team"] = np.where(df["was_home"], df["team_h"], df["team_a"]).astype(int)
    df["opp_team"] = np.where(df["was_home"], df["team_a"], df["team_h"]).astype(int)
    return df


def _player_info(current):
    cur = current.assign(player=current["id_x"].astype("int64"))
    return cur.set_index("player")[[
        "web_name", "now_cost", "chance_of_playing_next_round", "status", "element_type",
    ]]


def build_history(history, current):
    """Training rows: one per player per played fixture."""
    h = history[history["total_points"].notna()].copy()
    print(f"[build_history] played rows: {len(h)}")
    if h.empty:
        raise ValueError("No rows with total_points. Check the history file.")
    if h["round"].isna().any():
        raise ValueError(f"{h['round'].isna().sum()} played rows have no 'round' value.")

    h = add_season(h)
    h = _fixture_columns(h)
    h["GW"] = h["round"].astype(int)
    h["player"] = h["player_id"].astype("int64")
    h = h.join(_player_info(current)[["element_type"]], on="player")
    h["position"] = h["element_type"].map(ELEMENT_TYPE_MAP)

    matched = h["position"].notna().mean()
    print(f"[build_history] position match rate: {matched:.1%}")
    if pd.isna(matched) or matched < 0.95:
        raise ValueError(f"Only {matched:.1%} of history rows matched a position.")
    return h


def build_upcoming(history, current):
    """One row per player per fixture in the next gameweek.

    The history file already lists each player's unplayed fixtures, so no
    fixtures API call is needed. Double gameweeks give two rows per player.
    """
    unplayed = history[history["event"].notna()].copy()
    next_gw = int(unplayed["event"].min())
    up = unplayed[unplayed["event"] == next_gw].copy()
    print(f"[build_upcoming] gameweek {next_gw}: {len(up)} player-fixture rows")

    up = add_season(up)
    up = _fixture_columns(up)
    up["GW"] = next_gw
    up["season"] = int(up["season"].iloc[0])
    up["player"] = up["player_id"].astype("int64")
    up = up.join(_player_info(current), on="player")

    up["name"] = up["web_name"]
    up["position"] = up["element_type"].map(ELEMENT_TYPE_MAP)
    up["value"] = up["now_cost"]
    up["chance"] = up["chance_of_playing_next_round"].fillna(100) / 100

    missing = up["position"].isna().sum()
    if missing:
        raise ValueError(f"{missing} upcoming rows have no position. Check element_type.")
    return up