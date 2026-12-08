"""
ETL pipeline. Run this before launching the dashboard (`streamlit run app.py`)
so that all Parquet caches under data/ are fresh.

    python update_engine.py
"""
from datetime import datetime, timezone
import json
import os
import time
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import soccerdata as sd

from src.config import (
    CLUB_NAME_MAP,
    DATA_DIR,
    FPL_BOOTSTRAP_URL,
    FPL_ELEMENT_SUMMARY_URL,
    FPL_FIXTURES_URL,
    PATH_ADVANCED_STATS,
    PATH_EVENT_RAW,
    PATH_FIXTURE_RUN,
    PATH_FPL_FIXTURES,
    PATH_FPL_STATIC,
    PATH_FPL_TEAMS,
    PATH_NEXT_OPPONENT,
    PATH_PLAYER_HISTORY,
    PATH_SEASON_STATUS,
    PATH_TEAM_FORM,
)

ROLLING_WINDOW = 5  # number of most recent matches used for form ratings

STATIC_PLAYER_COLUMNS = [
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

HISTORY_COLUMNS = [
    "element", "round", "opponent_team", "was_home", "total_points",
    "minutes", "goals_scored", "assists", "clean_sheets", "saves", "bps",
    "expected_goals", "expected_assists", "expected_goals_conceded", "value",
]


def _ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def _season_start_year_from_dt(dt: datetime) -> str:
    """European football seasons run Aug-May: Jul-Dec belongs to `year/(year+1)`,
    Jan-Jun belongs to `(year-1)/year`."""
    start_year = dt.year if dt.month >= 7 else dt.year - 1
    return str(start_year)


def detect_active_season(
    events_df: pd.DataFrame | None = None,
    fixtures_df: pd.DataFrame | None = None,
    reference_date: datetime | None = None,
) -> str:
    """Dynamically detect the active FPL/EPL season start year (e.g., '2026'
    for the 2026/2027 campaign) from FPL events metadata, fixtures kickoff
    dates, cached season status, or the current calendar date."""
    if events_df is not None and not events_df.empty and "deadline_time" in events_df.columns:
        deadlines = pd.to_datetime(events_df["deadline_time"], errors="coerce", utc=True).dropna()
        if not deadlines.empty:
            return _season_start_year_from_dt(deadlines.min().to_pydatetime())

    if fixtures_df is None and os.path.exists(PATH_FPL_FIXTURES):
        try:
            fixtures_df = pd.read_parquet(PATH_FPL_FIXTURES, columns=["kickoff_time"], engine="pyarrow")
        except Exception:
            fixtures_df = None

    if fixtures_df is not None and not fixtures_df.empty and "kickoff_time" in fixtures_df.columns:
        kickoffs = pd.to_datetime(fixtures_df["kickoff_time"], errors="coerce", utc=True).dropna()
        if not kickoffs.empty:
            return _season_start_year_from_dt(kickoffs.min().to_pydatetime())

    if os.path.exists(PATH_SEASON_STATUS):
        try:
            with open(PATH_SEASON_STATUS) as f:
                cached_season = json.load(f).get("active_season")
            if cached_season:
                return str(cached_season)
        except Exception:
            pass

    now = reference_date or datetime.now(timezone.utc)
    return _season_start_year_from_dt(now)


def update_fpl_data():
    print("Initiating connection to FPL API...")
    try:
        response = requests.get(FPL_BOOTSTRAP_URL, timeout=15)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"Failed to fetch FPL bootstrap data: {e}")
        return

    data = response.json()

    players_df = pd.DataFrame(data["elements"])
    teams_df = pd.DataFrame(data["teams"])
    positions_df = pd.DataFrame(data["element_types"])
    events_df = pd.DataFrame(data["events"])

    active_season = detect_active_season(events_df=events_df)
    season_label = f"{active_season}/{int(active_season) + 1}"

    finished_events = int(events_df["finished"].sum()) if "finished" in events_df.columns else 0
    has_current_event = bool(events_df["is_current"].any()) if "is_current" in events_df.columns else False
    total_events = len(events_df)

    if finished_events == 0 and not has_current_event:
        season_status = "PRE_SEASON"
        status_message = (
            "No gameweek has started or finished yet — bootstrap-static is still serving "
            "carried-over data from the previous season (total_points, prices, xG, etc. have "
            "not been reset). Treat all player stats as stale until FPL opens the new season."
        )
    elif finished_events < total_events:
        season_status = "IN_PROGRESS"
        status_message = f"Season {season_label} in progress: {finished_events}/{total_events} gameweeks completed."
    else:
        season_status = "SEASON_COMPLETE"
        status_message = f"All gameweeks for the {season_label} season have been played."

    with open(PATH_SEASON_STATUS, "w") as f:
        json.dump({
            "active_season": active_season,
            "season_label": season_label,
            "season_status": season_status,
            "message": status_message,
            "finished_events": finished_events,
            "total_events": total_events,
        }, f)

    print(f"Season status ({season_label}): {season_status} — {status_message}")

    finished_events_for_minutes = max(finished_events, 1)  # avoid division by zero pre-season

    team_mapping = dict(zip(teams_df["id"], teams_df["name"]))
    players_df["team_name"] = players_df["team"].map(team_mapping)

    pos_mapping = dict(zip(positions_df["id"], positions_df["singular_name_short"]))
    players_df["position_name"] = players_df["element_type"].map(pos_mapping)

    players_df["rolling_minutes_per_match"] = (
        pd.to_numeric(players_df["minutes"], errors="coerce").fillna(0) / finished_events_for_minutes
    ).clip(upper=90).astype("float32")

    float_cols = [
        "ep_next", "form", "influence", "creativity", "threat", "ict_index",
        "expected_goals", "expected_assists", "expected_goal_involvements",
        "expected_goals_conceded", "selected_by_percent",
    ]
    for col in float_cols:
        if col in players_df.columns:
            players_df[col] = pd.to_numeric(players_df[col], errors="coerce").fillna(0.0).astype("float32")

    if "news" in players_df.columns:
        players_df["news"] = players_df["news"].fillna("").astype(str)

    selected_cols = [c for c in STATIC_PLAYER_COLUMNS if c in players_df.columns]
    clean_df = players_df[selected_cols].copy()

    clean_df.to_parquet(PATH_FPL_STATIC, engine="pyarrow", index=False)
    print(f"FPL data correctly mapped and serialized to {PATH_FPL_STATIC}")

    # Team strength table (used for FDR) straight from FPL's own ratings
    team_strength_cols = [c for c in teams_df.columns if "strength" in c]
    teams_df[["id", "name", "short_name"] + team_strength_cols].to_parquet(
        PATH_FPL_TEAMS, engine="pyarrow", index=False
    )


def update_fixtures():
    print("Fetching fixture list for FDR / rotation-risk modeling...")
    try:
        response = requests.get(FPL_FIXTURES_URL, timeout=15)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"Failed to fetch fixtures: {e}")
        return

    fixtures_df = pd.DataFrame(response.json())
    if fixtures_df.empty:
        print("No fixture data returned.")
        return

    fixtures_df.to_parquet(PATH_FPL_FIXTURES, engine="pyarrow", index=False)
    print(f"Fixtures serialized to {PATH_FPL_FIXTURES}")

    _update_next_opponent(fixtures_df)
    _update_fixture_run(fixtures_df, horizon=5)


def _update_next_opponent(fixtures_df: pd.DataFrame):
    """For every team, finds the earliest unplayed fixture and records the
    opponent + home/away split. Used to attach a real 'Opponent' column to
    the Custom xPts model instead of leaving it blank."""
    if not os.path.exists(PATH_FPL_TEAMS):
        print("Next-opponent step skipped: run update_fpl_data() first (needs team ID->name map).")
        return

    teams_df = pd.read_parquet(PATH_FPL_TEAMS, engine="pyarrow")
    team_names = dict(zip(teams_df["id"], teams_df["name"]))

    upcoming = fixtures_df[fixtures_df["finished"] == False].copy()  # noqa: E712
    if upcoming.empty:
        print("No upcoming fixtures found (season may be complete).")
        return

    upcoming = upcoming.sort_values("event", na_position="last")

    rows = []
    for team_id, team_name in team_names.items():
        team_fixtures = upcoming[(upcoming["team_h"] == team_id) | (upcoming["team_a"] == team_id)]
        if team_fixtures.empty:
            continue
        nxt = team_fixtures.iloc[0]
        is_home = nxt["team_h"] == team_id
        opponent_id = nxt["team_a"] if is_home else nxt["team_h"]
        rows.append({
            "Team": team_name,
            "Opponent": team_names.get(opponent_id, "Unknown"),
            "Is_Home": bool(is_home),
            "Gameweek": nxt.get("event"),
        })

    next_opp_df = pd.DataFrame(rows)
    next_opp_df.to_parquet(PATH_NEXT_OPPONENT, engine="pyarrow", index=False)
    print(f"Next-opponent table serialized to {PATH_NEXT_OPPONENT}")


def _update_fixture_run(fixtures_df: pd.DataFrame, horizon: int = 5):
    """Computes each team's average official FPL Fixture Difficulty
    Rating (1=easiest, 5=hardest) across their next `horizon` unplayed
    fixtures, plus a human-readable list of upcoming opponents. This is
    what lets Market Analysis flag 'good value, but a brutal run of
    fixtures coming up' instead of ranking on Points/Cost alone."""
    if not os.path.exists(PATH_FPL_TEAMS):
        print("Fixture-run step skipped: run update_fpl_data() first (needs team ID->name map).")
        return

    required_cols = {"team_h_difficulty", "team_a_difficulty", "team_h", "team_a", "finished", "event"}
    if not required_cols.issubset(fixtures_df.columns):
        print("Fixture-run step skipped: fixtures payload missing FDR/difficulty columns.")
        return

    teams_df = pd.read_parquet(PATH_FPL_TEAMS, engine="pyarrow")
    team_names = dict(zip(teams_df["id"], teams_df["name"]))
    team_short_names = dict(zip(teams_df["id"], teams_df.get("short_name", teams_df["name"])))

    upcoming = fixtures_df[fixtures_df["finished"] == False].copy()  # noqa: E712
    upcoming = upcoming.sort_values("event", na_position="last")

    rows = []
    for team_id, team_name in team_names.items():
        team_fixtures = upcoming[
            (upcoming["team_h"] == team_id) | (upcoming["team_a"] == team_id)
        ].head(horizon)

        if team_fixtures.empty:
            continue

        difficulties, opponent_labels = [], []
        for _, fx in team_fixtures.iterrows():
            is_home = fx["team_h"] == team_id
            opponent_id = fx["team_a"] if is_home else fx["team_h"]
            difficulty = fx["team_h_difficulty"] if is_home else fx["team_a_difficulty"]
            difficulties.append(difficulty)
            opp_code = team_short_names.get(opponent_id, "UNK")
            opponent_labels.append(f"{opp_code}({'H' if is_home else 'A'})")

        rows.append({
            "Team": team_name,
            "Fixture_Run": " / ".join(opponent_labels),
            "Avg_FDR": round(sum(difficulties) / len(difficulties), 2),
            "Games_Counted": len(difficulties),
        })

    fixture_run_df = pd.DataFrame(rows)
    fixture_run_df.to_parquet(PATH_FIXTURE_RUN, engine="pyarrow", index=False)
    print(f"Next-{horizon}-gameweek fixture difficulty serialized to {PATH_FIXTURE_RUN}")


def _team_finished_match_stats() -> tuple[dict[int, tuple[int, int]], int]:
    """Return ({team_id: (finished_count, latest_finished_round)}, global_finished_events)."""
    global_finished = 0
    if os.path.exists(PATH_SEASON_STATUS):
        try:
            with open(PATH_SEASON_STATUS) as f:
                global_finished = int(json.load(f).get("finished_events", 0))
        except Exception:
            global_finished = 0

    team_stats: dict[int, tuple[int, int]] = {}
    if not os.path.exists(PATH_FPL_FIXTURES):
        return team_stats, global_finished

    fx = pd.read_parquet(PATH_FPL_FIXTURES, engine="pyarrow")
    needed = {"finished", "event", "team_h", "team_a"}
    if fx.empty or not needed.issubset(fx.columns):
        return team_stats, global_finished

    fin = fx[fx["finished"].fillna(False).astype(bool)].copy()
    fin["event"] = pd.to_numeric(fin["event"], errors="coerce")
    fin = fin.dropna(subset=["event"])
    if fin.empty:
        return team_stats, global_finished

    home = fin[["team_h", "event"]].rename(columns={"team_h": "team_id"})
    away = fin[["team_a", "event"]].rename(columns={"team_a": "team_id"})
    combined = pd.concat([home, away], ignore_index=True)
    agg = combined.groupby("team_id")["event"].agg(["count", "max"])
    for tid, row in agg.iterrows():
        team_stats[int(tid)] = (int(row["count"]), int(row["max"]))

    return team_stats, max(global_finished, int(fin["event"].max()))


def update_player_history(sleep_seconds: float = 0.15):
    """Fetch per-gameweek player history from FPL element-summary/{id} for
    active players (minutes > 0) using connection pooling, jittered rate
    limiting, and incremental caching of already-finished gameweeks."""
    if not os.path.exists(PATH_FPL_STATIC):
        print("Player history skipped: run update_fpl_data() first.")
        return

    players_df = pd.read_parquet(PATH_FPL_STATIC, engine="pyarrow")
    if players_df.empty or "id" not in players_df.columns:
        print("Player history skipped: no player IDs found.")
        return

    active_players = players_df[pd.to_numeric(players_df["minutes"], errors="coerce").fillna(0) > 0].copy()
    if active_players.empty:
        print("Player history skipped: no active players with minutes > 0 (pre-season).")
        return

    team_stats, global_finished = _team_finished_match_stats()

    existing_df = pd.DataFrame(columns=HISTORY_COLUMNS)
    cached_summary: dict[int, tuple[int, int]] = {}
    if os.path.exists(PATH_PLAYER_HISTORY):
        try:
            existing_df = pd.read_parquet(PATH_PLAYER_HISTORY, engine="pyarrow")
            if not existing_df.empty and {"element", "round"}.issubset(existing_df.columns):
                agg = existing_df.groupby("element")["round"].agg(["count", "max"])
                for eid, row in agg.iterrows():
                    cached_summary[int(eid)] = (int(row["count"]), int(row["max"]))
        except Exception as e:
            print(f"Warning: could not read existing player history cache ({e}); rebuilding.")
            existing_df = pd.DataFrame(columns=HISTORY_COLUMNS)

    players_to_fetch: list[int] = []
    skipped_ids: set[int] = set()
    for _, prow in active_players.iterrows():
        pid = int(prow["id"])
        tid = int(prow["team"]) if "team" in prow and pd.notna(prow["team"]) else None
        cached = cached_summary.get(pid)

        is_up_to_date = False
        if cached is not None:
            cached_count, cached_max_round = cached
            if tid is not None and tid in team_stats:
                expected_count, expected_max_round = team_stats[tid]
                is_up_to_date = (
                    expected_count > 0
                    and cached_count >= expected_count
                    and cached_max_round >= expected_max_round
                )
            elif global_finished > 0:
                is_up_to_date = cached_max_round >= global_finished

        if is_up_to_date:
            skipped_ids.add(pid)
        else:
            players_to_fetch.append(pid)

    print(
        f"Syncing player gameweek history: {len(players_to_fetch)} to fetch, "
        f"{len(skipped_ids)} cached up-to-date."
    )

    if not players_to_fetch and not existing_df.empty:
        print(f"Player history cache already current at {PATH_PLAYER_HISTORY}")
        return

    fetched_frames: list[pd.DataFrame] = []
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    try:
        for idx, pid in enumerate(players_to_fetch):
            url = FPL_ELEMENT_SUMMARY_URL.format(player_id=pid)
            try:
                resp = session.get(url, timeout=10)
                resp.raise_for_status()
                history = resp.json().get("history", [])
                if history:
                    pdf = pd.DataFrame(history)
                    if "element" not in pdf.columns:
                        pdf["element"] = pid
                    cols = [c for c in HISTORY_COLUMNS if c in pdf.columns]
                    fetched_frames.append(pdf[cols])
            except requests.RequestException as e:
                print(f"Warning: failed element-summary/{pid}: {e}")

            if sleep_seconds > 0 and idx < len(players_to_fetch) - 1:
                time.sleep(sleep_seconds)
    finally:
        session.close()

    kept_existing = (
        existing_df[existing_df["element"].isin(skipped_ids)].copy()
        if not existing_df.empty and skipped_ids
        else pd.DataFrame(columns=HISTORY_COLUMNS)
    )

    parts = [df for df in [kept_existing, *fetched_frames] if not df.empty]
    if not parts:
        print("No player history records collected.")
        return

    combined = pd.concat(parts, ignore_index=True)
    for col in HISTORY_COLUMNS:
        if col not in combined.columns:
            combined[col] = 0

    combined = combined[HISTORY_COLUMNS].copy()
    for col in ["expected_goals", "expected_assists", "expected_goals_conceded"]:
        combined[col] = pd.to_numeric(combined[col], errors="coerce").fillna(0.0).astype("float32")
    combined["was_home"] = combined["was_home"].astype(bool)
    int_cols = [
        "element", "round", "opponent_team", "total_points", "minutes",
        "goals_scored", "assists", "clean_sheets", "saves", "bps", "value",
    ]
    for col in int_cols:
        combined[col] = pd.to_numeric(combined[col], errors="coerce").fillna(0).astype("int32")

    combined = combined.sort_values(["element", "round"]).reset_index(drop=True)
    combined.to_parquet(PATH_PLAYER_HISTORY, engine="pyarrow", index=False)
    print(f"Player gameweek history ({len(combined)} rows) serialized to {PATH_PLAYER_HISTORY}")


def update_event_data(season: str | None = None):
    active_season = season or detect_active_season()
    print(f"Initiating connection to Understat via soccerdata (season={active_season})...")
    try:
        understat = sd.Understat(leagues="ENG-Premier League", seasons=active_season)
        shots_df = understat.read_shot_events().reset_index()
    except Exception as e:
        print(f"Failed to fetch Understat event data: {e}")
        return

    schedule_df = None
    try:
        schedule_df = understat.read_schedule(include_matches_without_data=False).reset_index()
    except Exception as e:
        print(f"Note: Understat schedule fetch unavailable ({e}); pairing directly from shots.")

    shots_df.to_parquet(PATH_EVENT_RAW, engine="pyarrow", index=False)
    print(f"Spatial event data serialized to {PATH_EVENT_RAW}")

    _update_team_rolling_form(shots_df, schedule_df=schedule_df)


def _update_team_rolling_form(shots_df: pd.DataFrame, schedule_df: pd.DataFrame | None = None):
    """Derives rolling xG-for / xG-against per team from match-paired shot
    event data, used by predictor.py's Dixon-Coles strength ratings and by
    the Custom xPts fixture-difficulty multiplier."""
    if shots_df.empty:
        return

    team_col = next((c for c in ["team", "Team"] if c in shots_df.columns), None)
    xg_col = next((c for c in shots_df.columns if c.lower() == "xg"), None)
    match_col = next((c for c in ["game_id", "match_id", "game"] if c in shots_df.columns), None)
    date_col = next((c for c in ["date", "Date", "match_date"] if c in shots_df.columns), None)

    if not team_col or not xg_col or not match_col:
        print("Rolling form skipped: shot data missing team, match_id/game_id, or xG columns.")
        return

    df = shots_df.copy()
    df[xg_col] = pd.to_numeric(df[xg_col], errors="coerce").fillna(0.0)
    df[team_col] = df[team_col].astype(str).replace(CLUB_NAME_MAP)

    agg_spec: dict[str, str] = {xg_col: "sum"}
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        agg_spec[date_col] = "min"

    match_team = df.groupby([match_col, team_col], as_index=False).agg(agg_spec)
    match_team = match_team.rename(columns={xg_col: "xG_For"})

    # Ensure 0-shot teams from finished Understat matches are still accounted for
    if schedule_df is not None and not schedule_df.empty:
        sched_match_col = next((c for c in ["game_id", "match_id", "game"] if c in schedule_df.columns), None)
        if sched_match_col and {"home_team", "away_team"}.issubset(schedule_df.columns):
            sched = schedule_df.copy()
            sched["home_team"] = sched["home_team"].astype(str).replace(CLUB_NAME_MAP)
            sched["away_team"] = sched["away_team"].astype(str).replace(CLUB_NAME_MAP)
            existing_pairs = set(zip(match_team[match_col], match_team[team_col]))
            missing_rows = []
            for _, srow in sched.iterrows():
                mid = srow[sched_match_col]
                sdate = pd.to_datetime(srow.get("date"), errors="coerce") if date_col else None
                for t_name in (srow["home_team"], srow["away_team"]):
                    if (mid, t_name) not in existing_pairs:
                        row_dict = {match_col: mid, team_col: t_name, "xG_For": 0.0}
                        if date_col:
                            row_dict[date_col] = sdate
                        missing_rows.append(row_dict)
            if missing_rows:
                match_team = pd.concat([match_team, pd.DataFrame(missing_rows)], ignore_index=True)

    # Reconstruct conceded xG by pairing opposing teams within the same match
    match_total_xg = match_team.groupby(match_col)["xG_For"].transform("sum")
    match_team["xG_Against"] = (match_total_xg - match_team["xG_For"]).clip(lower=0.0)

    sort_cols = [date_col, match_col] if date_col else [match_col]
    match_team = match_team.sort_values(sort_cols, kind="mergesort")

    recent = match_team.groupby(team_col, group_keys=False).tail(ROLLING_WINDOW)
    form_df = recent.groupby(team_col, as_index=False).agg(
        Matches_Counted=(match_col, "count"),
        Rolling_xG=("xG_For", "sum"),
        Rolling_xGA=("xG_Against", "sum"),
    )
    form_df = form_df.rename(columns={team_col: "Team"})
    form_df["Rolling_xG"] = form_df["Rolling_xG"].round(4)
    form_df["Rolling_xGA"] = form_df["Rolling_xGA"].round(4)
    form_df["Rolling_xG_Diff"] = (form_df["Rolling_xG"] - form_df["Rolling_xGA"]).round(4)

    form_df.to_parquet(PATH_TEAM_FORM, engine="pyarrow", index=False)
    print(f"Rolling team form serialized to {PATH_TEAM_FORM}")


def update_advanced_fbref_data(season: str | None = None):
    active_season = season or detect_active_season()
    print(f"Initiating full-scale data extraction from FBref (EPL, season={active_season})...")
    try:
        fbref = sd.FBref(leagues="ENG-Premier League", seasons=active_season)

        standard_df = fbref.read_player_season_stats(stat_type="standard").reset_index()
        shooting_df = fbref.read_player_season_stats(stat_type="shooting").reset_index()
        misc_df = fbref.read_player_season_stats(stat_type="misc").reset_index()
    except Exception as e:
        print(f"Failed to fetch FBref data: {e}")
        return

    advanced_stats = standard_df.merge(shooting_df, on=["league", "season", "team", "player"], how="left")
    advanced_stats = advanced_stats.merge(misc_df, on=["league", "season", "team", "player"], how="left")

    advanced_stats.columns = [
        "_".join(col).strip() if isinstance(col, tuple) else str(col) for col in advanced_stats.columns
    ]

    advanced_stats.to_parquet(PATH_ADVANCED_STATS, engine="pyarrow", index=False)
    print(f"Professional grade metrics serialized to {PATH_ADVANCED_STATS}")


if __name__ == "__main__":
    _ensure_data_dir()
    update_fpl_data()
    update_fixtures()
    update_player_history()
    update_event_data()
    update_advanced_fbref_data()
    print("\nETL pipeline complete. Launch the dashboard with: streamlit run app.py")
