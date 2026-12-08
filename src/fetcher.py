"""
Local data access layer. Reads pre-serialized Parquet files produced by
update_engine.py. Uses Streamlit's cache when available so repeated tab
switches inside the dashboard don't re-hit disk unnecessarily.
"""
import json
import os
import pandas as pd
import requests

from src.config import (
    FPL_BOOTSTRAP_URL,
    PATH_FIXTURE_RUN,
    PATH_FPL_FIXTURES,
    PATH_FPL_STATIC,
    PATH_FPL_TEAMS,
    PATH_NEXT_OPPONENT,
    PATH_PLAYER_HISTORY,
    PATH_SEASON_STATUS,
    PATH_TEAM_FORM,
)

try:
    import streamlit as st
    _cache = st.cache_data(ttl=600)
except Exception:  # pragma: no cover - allows module use outside Streamlit
    def _cache(func):
        return func


PLAYER_COLUMNS = [
    "id", "first_name", "second_name", "web_name", "team", "team_name",
    "element_type", "position_name", "now_cost", "total_points", "event_points",
    "ep_next", "form", "minutes", "starts", "status",
    "chance_of_playing_next_round", "rolling_minutes_per_match",
    "goals_scored", "assists", "clean_sheets", "goals_conceded", "saves",
    "yellow_cards", "red_cards", "bps", "influence", "creativity", "threat",
    "ict_index", "expected_goals", "expected_assists",
    "expected_goal_involvements", "expected_goals_conceded",
    "cost_change_event", "cost_change_start", "selected_by_percent",
    "transfers_in_event", "transfers_out_event", "news",
]


@_cache
def get_fpl_players() -> pd.DataFrame:
    """Load the FPL player dataset from local Parquet cache first, falling
    back to the live FPL bootstrap-static API if the local file is missing."""
    if os.path.exists(PATH_FPL_STATIC):
        try:
            cached_df = pd.read_parquet(PATH_FPL_STATIC, engine="pyarrow")
            if not cached_df.empty:
                return cached_df
        except Exception as e:
            print(f"Failed to read local FPL cache ({PATH_FPL_STATIC}): {e}")

    try:
        response = requests.get(FPL_BOOTSTRAP_URL, timeout=10)
        response.raise_for_status()
        data = response.json()

        df = pd.DataFrame(data["elements"])
        teams_df = pd.DataFrame(data["teams"])
        positions_df = pd.DataFrame(data["element_types"])
        events_df = pd.DataFrame(data.get("events", []))

        team_map = dict(zip(teams_df["id"], teams_df["name"]))
        pos_map = dict(zip(positions_df["id"], positions_df["singular_name_short"]))

        df["team_name"] = df["team"].map(team_map)
        df["position_name"] = df["element_type"].map(pos_map)

        finished_events = (
            max(int(events_df["finished"].sum()), 1)
            if not events_df.empty and "finished" in events_df.columns
            else 1
        )
        df["rolling_minutes_per_match"] = (
            pd.to_numeric(df["minutes"], errors="coerce").fillna(0) / finished_events
        ).clip(upper=90).astype("float32")

        existing_columns = [col for col in PLAYER_COLUMNS if col in df.columns]
        return df[existing_columns].copy()
    except requests.exceptions.RequestException as e:
        print(f"Failed to fetch FPL bootstrap API fallback: {e}")
        return pd.DataFrame()


@_cache
def get_team_rolling_form() -> pd.DataFrame:
    """Load rolling xG/xGA per team (last-5-match window), used by the
    Dixon-Coles predictor and the Custom xPts model."""
    if os.path.exists(PATH_TEAM_FORM):
        return pd.read_parquet(PATH_TEAM_FORM, engine="pyarrow")
    return pd.DataFrame()


@_cache
def get_fpl_team_strengths() -> pd.DataFrame:
    """Load FPL's own official team strength ratings (attack/defense,
    home/away). This is the basis for the Custom xPts Fixture Difficulty
    Rating multiplier."""
    if os.path.exists(PATH_FPL_TEAMS):
        return pd.read_parquet(PATH_FPL_TEAMS, engine="pyarrow")
    return pd.DataFrame()


@_cache
def get_next_opponent() -> pd.DataFrame:
    """Load each team's next unplayed fixture (opponent + home/away),
    derived from the fixtures endpoint by update_engine.py."""
    if os.path.exists(PATH_NEXT_OPPONENT):
        return pd.read_parquet(PATH_NEXT_OPPONENT, engine="pyarrow")
    return pd.DataFrame()


@_cache
def get_fixture_run() -> pd.DataFrame:
    """Load each team's average official FPL FDR (1=easiest, 5=hardest) over
    their next 5 unplayed fixtures, plus a readable list of opponents."""
    if os.path.exists(PATH_FIXTURE_RUN):
        return pd.read_parquet(PATH_FIXTURE_RUN, engine="pyarrow")
    return pd.DataFrame()


@_cache
def get_season_status() -> dict:
    """Load the season-status flag written by update_engine.py
    (PRE_SEASON / IN_PROGRESS / SEASON_COMPLETE), used to warn the user
    when displayed stats are still carried over from the previous season."""
    if os.path.exists(PATH_SEASON_STATUS):
        with open(PATH_SEASON_STATUS) as f:
            return json.load(f)
    return {"season_status": "UNKNOWN", "message": "Run update_engine.py to determine season status."}


@_cache
def get_all_fixtures() -> pd.DataFrame:
    """Load the complete FPL fixture list for the entire season."""
    if os.path.exists(PATH_FPL_FIXTURES):
        return pd.read_parquet(PATH_FPL_FIXTURES, engine="pyarrow")
    return pd.DataFrame()


@_cache
def get_player_history() -> pd.DataFrame:
    """Load per-gameweek player history serialized by update_engine.py."""
    if os.path.exists(PATH_PLAYER_HISTORY):
        return pd.read_parquet(PATH_PLAYER_HISTORY, engine="pyarrow")
    return pd.DataFrame()
