"""Leakage-safe feature engineering. Every feature uses only earlier gameweeks."""
import numpy as np
import pandas as pd

PLAYER = "player"        # player code, stable across seasons
POSITION = "position"    # GK / DEF / MID / FWD
TEAM = "team"
OPP_TEAM = "opp_team"
SEASON = "season"        # start year, e.g. 2025 for 2025/26
GW = "GW"
TARGET = "total_points"
MINUTES = "minutes"
PRICE = "value"          # tenths of a million
HOME = "was_home"

FORM_COLS = ["total_points", "minutes", "goals_scored", "assists",
             "clean_sheets", "bps", "ict_index"]
WINDOWS = (3, 6)
POSITIONS = ["GK", "DEF", "MID", "FWD"]

FEATURES = (
    [f"{c}_{s}" for c in FORM_COLS for s in ("roll3", "roll6", "career")]
    + ["opp_def_roll", HOME, PRICE, "difficulty"]
    + [f"pos_{p}" for p in POSITIONS]
)


def add_time_index(df):
    df = df.sort_values([SEASON, GW]).reset_index(drop=True)
    df["t"] = df.groupby([SEASON, GW], sort=False).ngroup()
    return df


def add_form_features(df):
    g = df.groupby(PLAYER)
    for col in FORM_COLS:
        for w in WINDOWS:
            df[f"{col}_roll{w}"] = g[col].transform(
                lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        df[f"{col}_career"] = g[col].transform(
            lambda s: s.shift(1).expanding().mean())
    return df


def add_opponent_strength(df, window=5):
    """Rolling goals conceded by each team, as of before that gameweek.
    Deduplicates by fixture so a double gameweek averages its two games."""
    team_gw = (df.drop_duplicates([TEAM, "fixture"])
                 .groupby([TEAM, "t"], as_index=False)["goals_conceded"].mean()
                 .sort_values([TEAM, "t"]))
    team_gw["opp_def_roll"] = team_gw.groupby(TEAM)["goals_conceded"].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    lookup = (team_gw[[TEAM, "t", "opp_def_roll"]]
              .rename(columns={TEAM: OPP_TEAM}))
    return df.merge(lookup, on=[OPP_TEAM, "t"], how="left")


def build_features(df):
    df = add_time_index(df)
    df = add_form_features(df)
    df = add_opponent_strength(df)
    df[HOME] = df[HOME].astype(float)
    for p in POSITIONS:
        df[f"pos_{p}"] = (df[POSITION] == p).astype(float)
    return df


def predict_next_gameweek(model, history, upcoming):
    """Predict the upcoming gameweek, one row per player.

    Double gameweeks are summed across fixtures; `fixtures` shows how many.
    """
    history = history.assign(_upcoming=False)
    upcoming = upcoming.assign(_upcoming=True)
    feats = build_features(pd.concat([history, upcoming], ignore_index=True))
    nxt = feats[feats["_upcoming"]].copy()

    availability = nxt["chance"].to_numpy()
    if hasattr(model, "predict_play_prob"):
        model_play = model.predict_play_prob(nxt)
    else:
        model_play = np.ones(len(nxt))

    nxt["p_play"] = model_play * availability
    nxt["xp"] = model.predict(nxt) * availability
    nxt["price"] = nxt[PRICE] / 10

    per_player = (nxt.groupby(["player", "name", "team", "position", "status"], as_index=False)
                     .agg(price=("price", "first"),
                          p_play=("p_play", "mean"),
                          xp=("xp", "sum"),
                          fixtures=("xp", "size")))
    return per_player
