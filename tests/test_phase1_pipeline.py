from datetime import datetime, timezone
import json
import pandas as pd
import pytest

from src.club_colors import CLUB_COLORS
import src.config as config
import src.fetcher as fetcher
from src.predictor import compute_league_standings
from src.visuals import TEAM_COLORS, create_scatter_plot, create_xpts_vs_cost_chart
import update_engine


def test_config_constants_preserved():
    assert hasattr(config, "PATH_FIXTURE_RUN")
    assert config.PATH_FIXTURE_RUN.endswith("team_fixture_run.parquet")
    assert config.PATH_PLAYER_HISTORY.endswith("fpl_player_history.parquet")
    assert config.CLUB_NAME_MAP["Manchester United"] == "Man Utd"
    assert config.CLUB_NAME_MAP["Nottingham Forest"] == "Nott'm Forest"


def test_detect_active_season_2026_2027():
    events = pd.DataFrame({"deadline_time": ["2026-08-21T17:30:00Z", "2027-05-30T13:00:00Z"]})
    assert update_engine.detect_active_season(events_df=events) == "2026"

    dec_2026 = datetime(2026, 12, 8, tzinfo=timezone.utc)
    feb_2027 = datetime(2027, 2, 10, tzinfo=timezone.utc)
    assert update_engine.detect_active_season(reference_date=dec_2026) == "2026"
    assert update_engine.detect_active_season(reference_date=feb_2027) == "2026"


def test_rolling_xga_is_match_paired_not_league_average(tmp_path, monkeypatch):
    out_path = tmp_path / "team_rolling_form.parquet"
    monkeypatch.setattr(update_engine, "PATH_TEAM_FORM", str(out_path))

    # Match 1: Arsenal 2.0 xG vs Man Utd 0.5 xG
    # Match 2: Arsenal 1.2 xG vs Liverpool 1.8 xG
    shots = pd.DataFrame({
        "game_id": [1, 1, 1, 2, 2],
        "date": ["2026-09-01", "2026-09-01", "2026-09-01", "2026-09-08", "2026-09-08"],
        "team": ["Arsenal", "Arsenal", "Manchester United", "Arsenal", "Liverpool"],
        "xg": [1.1, 0.9, 0.5, 1.2, 1.8],
    })
    update_engine._update_team_rolling_form(shots)

    res = pd.read_parquet(out_path).set_index("Team")
    assert res.loc["Arsenal", "Matches_Counted"] == 2
    assert res.loc["Arsenal", "Rolling_xG"] == pytest.approx(3.2)
    assert res.loc["Arsenal", "Rolling_xGA"] == pytest.approx(2.3)
    assert res.loc["Arsenal", "Rolling_xG_Diff"] == pytest.approx(0.9)

    assert res.loc["Man Utd", "Rolling_xG"] == pytest.approx(0.5)
    assert res.loc["Man Utd", "Rolling_xGA"] == pytest.approx(2.0)
    assert res.loc["Liverpool", "Rolling_xG"] == pytest.approx(1.8)
    assert res.loc["Liverpool", "Rolling_xGA"] == pytest.approx(1.2)


def test_fetcher_reads_local_cache_first_then_api_fallback(tmp_path, monkeypatch):
    cache_file = tmp_path / "fpl_static.parquet"
    pd.DataFrame({"id": [1], "first_name": ["Cached"], "rolling_minutes_per_match": [90.0]}).to_parquet(
        cache_file, engine="pyarrow", index=False
    )
    monkeypatch.setattr(fetcher, "PATH_FPL_STATIC", str(cache_file))

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("Live API should not be called when local Parquet exists")

    monkeypatch.setattr(fetcher.requests, "get", _fail_if_called)
    if hasattr(fetcher.get_fpl_players, "clear"):
        fetcher.get_fpl_players.clear()
    df_cached = fetcher.get_fpl_players()
    assert df_cached.loc[0, "first_name"] == "Cached"
    assert df_cached.loc[0, "rolling_minutes_per_match"] == pytest.approx(90.0)

    # Now verify fallback when local Parquet is missing
    missing_file = tmp_path / "missing.parquet"
    monkeypatch.setattr(fetcher, "PATH_FPL_STATIC", str(missing_file))
    if hasattr(fetcher.get_fpl_players, "clear"):
        fetcher.get_fpl_players.clear()

    class _MockResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "elements": [{
                    "id": 7, "first_name": "Live", "second_name": "Player", "web_name": "Player",
                    "team": 1, "element_type": 3, "now_cost": 80, "total_points": 50,
                    "event_points": 8, "ep_next": "5.5", "form": "6.0", "minutes": 450,
                    "starts": 5, "status": "a", "chance_of_playing_next_round": 100,
                    "goals_scored": 3, "assists": 2, "clean_sheets": 1, "goals_conceded": 4,
                    "saves": 0, "yellow_cards": 1, "red_cards": 0, "bps": 100,
                    "influence": "100.0", "creativity": "80.0", "threat": "90.0", "ict_index": "27.0",
                    "expected_goals": "2.4", "expected_assists": "1.5",
                    "expected_goal_involvements": "3.9", "expected_goals_conceded": "4.0",
                    "cost_change_event": 1, "cost_change_start": 2,
                    "selected_by_percent": "12.5", "transfers_in_event": 1000,
                    "transfers_out_event": 200, "news": "",
                }],
                "teams": [{"id": 1, "name": "Arsenal"}],
                "element_types": [{"id": 3, "singular_name_short": "MID"}],
                "events": [{"finished": True}] * 5,
            }

    monkeypatch.setattr(fetcher.requests, "get", lambda *a, **kw: _MockResp())
    df_live = fetcher.get_fpl_players()
    assert df_live.loc[0, "first_name"] == "Live"
    assert df_live.loc[0, "team_name"] == "Arsenal"
    assert df_live.loc[0, "position_name"] == "MID"
    assert df_live.loc[0, "rolling_minutes_per_match"] == pytest.approx(90.0)


def test_compute_league_standings_and_form():
    teams = pd.DataFrame({"id": [1, 2, 3], "name": ["Arsenal", "Chelsea", "Liverpool"]})
    fixtures = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "event": [1, 2, 3, 4],
        "kickoff_time": [
            "2026-08-21T19:00:00Z",
            "2026-08-28T19:00:00Z",
            "2026-09-05T14:00:00Z",
            "2026-09-12T14:00:00Z",
        ],
        "team_h": [1, 2, 1, 3],
        "team_a": [2, 3, 3, 1],
        "team_h_score": [2, 1, 0, None],
        "team_a_score": [0, 1, 3, None],
        "finished": [True, True, True, False],
    })
    table = compute_league_standings(fixtures, teams)
    assert list(table["Team"]) == ["Liverpool", "Arsenal", "Chelsea"]
    assert list(table["Pts"]) == [4, 3, 1]
    assert list(table["Pos"]) == [1, 2, 3]
    assert table.loc[table["Team"] == "Liverpool", "Form"].iloc[0] == "D W"
    assert table.loc[table["Team"] == "Arsenal", "GD"].iloc[0] == -1


def test_scatter_plot_tooltip_uses_vorp_and_xg_xa_delta():
    df = pd.DataFrame({
        "First Name": ["Bukayo"],
        "Last Name": ["Saka"],
        "Team": ["Arsenal"],
        "Position": ["MID"],
        "Cost": [10.0],
        "Total Points": [85],
        "Form": [7.5],
        "VORP": [15.45],
        "xG_xA_Delta": [1.25],
        "Ownership_Pct": [35.0],
    })
    charts = create_scatter_plot(df)
    assert len(charts) == 1
    spec_dict = charts[0].to_dict()
    spec_json = json.dumps(spec_dict, ensure_ascii=False)
    assert "VORP" in spec_json
    assert "xG_xA_Delta" in spec_json
    assert "Form" in spec_json
    assert "Value (Pts/Cost)" not in spec_json
    assert "£.1f" not in spec_json
    assert '"title": "Cost (£M)"' in spec_json
    assert "params" in spec_dict  # .interactive() attaches zoom/pan selection params

    cost_tip = next(t for t in spec_dict["encoding"]["tooltip"] if t.get("field") == "Cost")
    assert cost_tip["format"] == ".1f"
    assert cost_tip["title"] == "Cost (£M)"

    xpts_df = pd.DataFrame({
        "Player": ["Bukayo Saka"],
        "Team": ["Arsenal"],
        "Position": ["MID"],
        "Cost": [10.0],
        "Custom_xPts": [7.2],
    })
    xpts_dict = create_xpts_vs_cost_chart(xpts_df).to_dict()
    xpts_spec = json.dumps(xpts_dict, ensure_ascii=False)
    assert "£.1f" not in xpts_spec
    assert '"title": "Cost (£M)"' in xpts_spec
    xpts_cost_tip = next(t for t in xpts_dict["encoding"]["tooltip"] if t.get("field") == "Cost")
    assert xpts_cost_tip["format"] == ".1f"
    assert xpts_cost_tip["title"] == "Cost (£M)"


def test_promoted_2026_2027_club_colors_present():
    expected = {
        "Hull City": "#F5A12D",
        "Coventry City": "#77C5E8",
        "Ipswich Town": "#0053A0",
    }
    for club, hex_color in expected.items():
        assert TEAM_COLORS.get(club) == hex_color
        assert CLUB_COLORS.get(club) == hex_color
