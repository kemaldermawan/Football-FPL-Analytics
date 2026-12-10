from math import exp, factorial

import numpy as np
import pandas as pd
import pytest

from src.predictor import calculate_clean_sheet_probability, generate_score_matrix
from src.probabilistic_models import calculate_expected_bps, rank_bonus_points_softmax
from src.xpts_engine import (
    _shrunk_per90,
    build_fixture_expectations,
    compute_xpts_matrix,
    expected_goals_conceded_penalty,
    expected_save_points,
    league_goals_per_team_match,
)

TEAM_MAP = {1: "A", 2: "B", 3: "C"}


def _fx(rows):
    base = pd.Timestamp("2026-11-07T15:00:00Z")
    return pd.DataFrame([{
        "event": gw, "team_h": h, "team_a": a, "finished": False,
        "kickoff_time": (base + pd.Timedelta(days=7 * i)).isoformat(),
    } for i, (gw, h, a) in enumerate(rows)])


def _flat():
    return pd.DataFrame({"Team": ["A", "B", "C"], "Attack_Strength": [1.0] * 3, "Defense_Vulnerability": [1.0] * 3})


def _player(pos="FWD", minutes=540, xg=0.0, xa=0.0, chance=None, team="A", status="a"):
    return {"Team": team, "Position": pos, "Minutes": minutes, "xG": xg, "xA": xa,
            "Chance_of_Playing": chance, "status": status}


def test_blank_and_double_gameweeks():
    # A: double in GW7 (two home games), blank in GW8, single in GW9
    fx = _fx([(7, 1, 2), (7, 1, 3), (9, 1, 2), (8, 2, 3)])
    table = build_fixture_expectations(fx, _flat(), TEAM_MAP)
    players = pd.DataFrame([_player()])   # FWD, no attacking output: appearance + baseline softmax bonus
    mat, gws = compute_xpts_matrix(players, table, {"A": 6, "B": 6, "C": 6}, n_gws=3)

    assert gws == [7, 8, 9]
    assert mat.loc[0, "xPts_GW2"] == 0.0                              # blank
    assert 2.0 < mat.loc[0, "xPts_GW3"] < 2.5                         # appearance (2.0) + small softmax bonus
    assert mat.loc[0, "xPts_GW1"] == pytest.approx(2 * mat.loc[0, "xPts_GW3"])  # double


def test_weaker_opponent_means_more_points():
    ratings = pd.DataFrame({"Team": ["A", "B", "C"], "Attack_Strength": [1.0, 1.0, 1.0],
                            "Defense_Vulnerability": [1.0, 0.6, 1.4]})   # B solid, C leaky
    fx = _fx([(7, 1, 2), (8, 1, 3)])
    table = build_fixture_expectations(fx, ratings, TEAM_MAP)
    players = pd.DataFrame([_player("MID", xg=3.0, xa=2.0), _player("DEF", xg=1.0, xa=1.0)])
    mat, _ = compute_xpts_matrix(players, table, {"A": 6, "B": 6, "C": 6}, n_gws=2)
    assert (mat["xPts_GW2"] > mat["xPts_GW1"]).all()     # leaky C beats solid B


def test_clean_sheet_depends_on_opponent_attack_and_own_defence():
    ratings = pd.DataFrame({"Team": ["A", "B", "C"], "Attack_Strength": [1.0, 1.5, 0.6],
                            "Defense_Vulnerability": [1.0, 1.0, 1.0]})
    fx = _fx([(7, 1, 2), (8, 1, 3)])    # GW7 vs potent B, GW8 vs toothless C (both home)
    table = build_fixture_expectations(fx, ratings, TEAM_MAP).set_index(["GW", "Team"])
    assert table.loc[(8, "A"), "P_CS"] > table.loc[(7, "A"), "P_CS"]
    assert table.loc[(8, "A"), "E_GC_Pen"] < table.loc[(7, "A"), "E_GC_Pen"]


def test_availability_and_minutes():
    fx = _fx([(7, 1, 2)])
    table = build_fixture_expectations(fx, _flat(), TEAM_MAP)
    players = pd.DataFrame([
        _player(),                        # healthy 90-minute starter
        _player(chance=50),               # 50% to play
        _player(chance=0),                # ruled out
        _player(status="u"),              # unavailable
        _player(minutes=0),               # never played
    ])
    mat, _ = compute_xpts_matrix(players, table, {"A": 6}, n_gws=1)
    col = mat["xPts_GW1"].tolist()
    assert col[0] > 2.0
    assert col[1] == pytest.approx(0.5 * col[0], rel=0.05)
    assert col[2] == 0.0 and col[3] == 0.0 and col[4] == 0.0


def test_small_samples_are_shrunk_toward_position_average():
    players = pd.DataFrame([
        {"Position": "MID", "xG": 0.5, "Minutes": 30},     # cameo: raw 1.5 xG/90
        {"Position": "MID", "xG": 2.0, "Minutes": 900},    # regular: 0.2 xG/90
        {"Position": "MID", "xG": 2.0, "Minutes": 900},
    ])
    exposure = players["Minutes"] / 90.0
    rate = _shrunk_per90(players, "xG", exposure, prior_90s=3.0)
    position_avg = 4.5 / (players["Minutes"].sum() / 90.0)      # ~0.22 xG per 90
    assert rate[0] < 0.5                                       # raw cameo rate is 1.5 per 90
    assert abs(rate[0] - position_avg) < abs(rate[0] - 1.5)    # much closer to the average than to the raw rate
    assert rate[1] == pytest.approx(0.2, abs=0.03)             # big sample barely moves


def test_goals_conceded_penalty_matches_brute_force_and_is_monotonic():
    mu = 1.7
    from math import factorial, exp
    brute = sum((k // 2) * exp(-mu) * mu ** k / factorial(k) for k in range(0, 40))
    assert expected_goals_conceded_penalty(mu)[0] == pytest.approx(brute, abs=1e-6)
    assert expected_goals_conceded_penalty(0.0)[0] == 0.0
    vals = expected_goals_conceded_penalty([0.5, 1.0, 2.0, 3.0])
    assert (np.diff(vals) > 0).all()


def test_own_key_absences_reduce_own_attack_multiplier_only():
    fx = _fx([(7, 1, 2)])
    base = build_fixture_expectations(fx, _flat(), TEAM_MAP).set_index("Team")
    hurt = build_fixture_expectations(fx, _flat(), TEAM_MAP, key_absences={"A": 0.2}).set_index("Team")
    assert hurt.loc["A", "Att_Mult"] < base.loc["A", "Att_Mult"]
    assert hurt.loc["B", "Att_Mult"] > base.loc["B", "Att_Mult"]   # A now leaks more


def test_league_goal_average():
    fx = pd.DataFrame({"team_h_score": [2] * 10, "team_a_score": [1] * 10, "finished": [True] * 10})
    assert league_goals_per_team_match(fx) == pytest.approx(1.5)
    assert league_goals_per_team_match(fx.head(3)) == pytest.approx(1.4)   # too few -> default


def test_p_cs_comes_from_dixon_coles_matrix():
    fx = _fx([(7, 1, 2)])
    table = build_fixture_expectations(fx, _flat(), TEAM_MAP).set_index("Team")
    xgf_h = table.loc["A", "xGF"]
    xgf_a = table.loc["A", "xGA"]
    dc_mat = generate_score_matrix(xgf_h, xgf_a, max_goals=12)
    dc_pcs_home, dc_pcs_away = calculate_clean_sheet_probability(dc_mat)

    assert table.loc["A", "P_CS"] == pytest.approx(dc_pcs_home)
    assert table.loc["B", "P_CS"] == pytest.approx(dc_pcs_away)
    # Dixon-Coles adjusts the joint 0-0 scoreline probability while preserving marginals
    indep_00 = exp(-xgf_h) * exp(-xgf_a)
    assert dc_mat.loc["Home 0", "Away 0"] > indep_00


def test_goalkeeper_save_points_poisson_and_xga_scaling():
    mu = 3.2
    brute = sum((s // 3) * exp(-mu) * mu ** s / factorial(s) for s in range(0, 40))
    assert expected_save_points(mu)[0] == pytest.approx(brute, abs=1e-6)
    assert expected_save_points(0.0)[0] == 0.0
    assert (np.diff(expected_save_points([1.0, 2.5, 4.0, 6.0])) > 0).all()

    # GKP vs DEF with identical non-save attributes: delta isolates E[Saves]
    ratings = pd.DataFrame({
        "Team": ["A", "B", "C"],
        "Attack_Strength": [1.0, 1.6, 0.5],
        "Defense_Vulnerability": [1.0, 1.0, 1.0],
    })
    fx = _fx([(7, 1, 2), (8, 1, 3)])  # GW7 vs high-shot B, GW8 vs low-shot C
    table = build_fixture_expectations(fx, ratings, TEAM_MAP)
    players = pd.DataFrame([
        _player("GKP", minutes=540, xg=0.0, xa=0.0, team="A"),
        _player("DEF", minutes=540, xg=0.0, xa=0.0, team="A"),
    ])
    mat, _ = compute_xpts_matrix(players, table, {"A": 6, "B": 6, "C": 6}, n_gws=2)

    save_delta_vs_potent = mat.loc[0, "xPts_GW1"] - mat.loc[1, "xPts_GW1"]
    save_delta_vs_weak = mat.loc[0, "xPts_GW2"] - mat.loc[1, "xPts_GW2"]
    assert save_delta_vs_potent > save_delta_vs_weak > 0.0


def test_yellow_card_penalty_scales_with_rate_and_minutes():
    fx = _fx([(7, 1, 2)])
    table = build_fixture_expectations(fx, _flat(), TEAM_MAP)
    players = pd.DataFrame([
        {**_player("MID", minutes=540, xg=1.5, xa=1.5, team="A"), "yellow_cards": 0},
        {**_player("MID", minutes=540, xg=1.5, xa=1.5, team="A"), "yellow_cards": 6},
        {**_player("MID", minutes=540, xg=1.5, xa=1.5, chance=50, team="A"), "yellow_cards": 6},
    ])
    mat, _ = compute_xpts_matrix(players, table, {"A": 6, "B": 6}, n_gws=1)
    assert mat.loc[0, "xPts_GW1"] > mat.loc[1, "xPts_GW1"]
    # Zero cards vs 6 cards in 6 matches (~0.67 YC/90 shrunk) gives clear negative penalty
    assert mat.loc[0, "xPts_GW1"] - mat.loc[1, "xPts_GW1"] > 0.3
    # 50% availability halves total expected points (including card penalty)
    assert mat.loc[2, "xPts_GW1"] == pytest.approx(0.5 * mat.loc[1, "xPts_GW1"], rel=0.05)


def test_calculate_expected_bps_fixes_cumulative_bug_and_uses_context():
    # Season cumulative totals over 10 matches: should produce per-match xBPS, NOT 9.0*24=216+
    df = pd.DataFrame([
        {
            "Team": "A", "Position": "FWD", "Minutes": 900,
            "expected_goals": 9.0, "expected_assists": 4.5,
            "goals_scored": 8, "assists": 4, "clean_sheets": 2, "bps": 260,
        },
        {
            "Team": "A", "Position": "DEF", "Minutes": 900,
            "expected_goals": 0.5, "expected_assists": 1.0,
            "goals_scored": 0, "assists": 1, "clean_sheets": 4, "bps": 180,
        },
        {
            "Team": "B", "Position": "MID", "Minutes": 900,
            "expected_goals": 1.0, "expected_assists": 1.0,
            "goals_scored": 1, "assists": 1, "clean_sheets": 2, "bps": 120,
        },
    ])

    fx_high_cs = pd.DataFrame([
        {"GW": 7, "Team": "A", "Opponent": "B", "Venue": "H", "xGF": 2.2, "xGA": 0.5, "P_CS": 0.60, "Att_Mult": 1.2},
        {"GW": 7, "Team": "B", "Opponent": "A", "Venue": "A", "xGF": 0.5, "xGA": 2.2, "P_CS": 0.10, "Att_Mult": 0.6},
    ])
    fx_low_cs = pd.DataFrame([
        {"GW": 7, "Team": "A", "Opponent": "B", "Venue": "H", "xGF": 2.2, "xGA": 2.3, "P_CS": 0.10, "Att_Mult": 1.2},
        {"GW": 7, "Team": "B", "Opponent": "A", "Venue": "A", "xGF": 2.3, "xGA": 2.2, "P_CS": 0.10, "Att_Mult": 1.2},
    ])

    out_high = calculate_expected_bps(df, fixture_context=fx_high_cs, team_matches={"A": 10, "B": 10})
    out_low = calculate_expected_bps(df, fixture_context=fx_low_cs, team_matches={"A": 10, "B": 10})

    # Per-90 scale sanity: FWD xBPS is realistic (~30-45), never cumulative (~250+)
    assert 15.0 < out_high.loc[0, "Proj_xBPS"] < 55.0
    # DEF xBPS strictly responds to actual fixture P_CS (60% vs 10%)
    assert out_high.loc[1, "Proj_xBPS"] > out_low.loc[1, "Proj_xBPS"] + 5.0
    # Softmax ranking orders star FWD above lower-xBPS opponent MID and stays in [0, 3]
    assert 0.0 <= out_high.loc[2, "Proj_Bonus_Points"] < out_high.loc[0, "Proj_Bonus_Points"] <= 3.0


def test_softmax_bonus_ranking_conservation_and_ordering():
    xbps = np.array([35.0, 26.0, 20.0] + [12.0] * 19)
    bonus = rank_bonus_points_softmax(xbps)
    assert bonus.sum() == pytest.approx(6.0, abs=1e-6)
    assert bonus[0] > bonus[1] > bonus[2] > bonus[3]
    assert np.all((bonus >= 0.0) & (bonus <= 3.0))

    # Integrated inside compute_xpts_matrix: higher BPS teammate earns higher xPts
    fx = _fx([(7, 1, 2)])
    table = build_fixture_expectations(fx, _flat(), TEAM_MAP)
    players = pd.DataFrame([
        {**_player("MID", minutes=540, xg=2.0, xa=1.0, team="A"), "bps": 210},
        {**_player("MID", minutes=540, xg=2.0, xa=1.0, team="A"), "bps": 90},
    ])
    mat, _ = compute_xpts_matrix(players, table, {"A": 6, "B": 6}, n_gws=1)
    assert mat.loc[0, "xPts_GW1"] > mat.loc[1, "xPts_GW1"]
