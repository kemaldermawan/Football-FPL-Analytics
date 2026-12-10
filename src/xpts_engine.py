"""
Per-gameweek expected-points (xPts) engine.

Builds a player x gameweek matrix of expected FPL points from first
principles across all seven probabilistic scoring components:

  * Appearance points (P_any + P_60)
  * Attacking returns (shrunk per-90 xG / xA modulated by Dixon-Coles Att_Mult)
  * Clean sheets (actual P_CS from the Dixon-Coles bivariate score matrix)
  * Goals-conceded penalty (Poisson expectation of floor(GC / 2))
  * Goalkeeper save points (Poisson expectation of floor(Saves / 3) from xGA)
  * Fixture-contextual Bonus Points (per-90 xBPS ranked per match via Softmax)
  * Yellow-card penalties (shrunk per-90 yellow card rate x expected minutes)
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.custom_xpts import iter_fixture_ratings
from src.predictor import calculate_clean_sheet_probability, generate_score_matrix
from src.probabilistic_models import (
    BONUS_SOFTMAX_TAU,
    CAMEO_MINUTES,
    STARTER_MINUTES,
    _first_present,
    compute_baseline_xbps,
    compute_match_bonus_points,
    compute_player_xbps_components,
    shrunk_per90_series,
)

HOME_GOAL_FACTOR = 1.12        # home side's goals x1.12, away side's / 1.12 (ratio ~1.25)
DEFAULT_LEAGUE_GOALS = 1.40    # goals per team per match when too few results exist
MIN_MATCHES_FOR_LEAGUE_AVG = 10

GOAL_POINTS = {"GKP": 6, "DEF": 6, "MID": 5, "FWD": 4}
CS_POINTS = {"GKP": 4, "DEF": 4, "MID": 1, "FWD": 0}
GC_PENALTY_WEIGHT = {"GKP": 1.0, "DEF": 1.0, "MID": 0.0, "FWD": 0.0}  # -1 per 2 goals conceded
ASSIST_POINTS = 3.0
DEFAULT_SAVES_PER_XGA = 2.2    # EPL baseline ~3.1 GKP saves per ~1.40 xGA
CARD_PENALTY_WEIGHT = 1.0      # -1 pt per expected yellow card


def league_goals_per_team_match(fixtures_df: pd.DataFrame, default: float = DEFAULT_LEAGUE_GOALS) -> float:
    """Average goals scored by one team in one match, from finished fixtures."""
    needed = {"team_h_score", "team_a_score", "finished"}
    if fixtures_df is None or fixtures_df.empty or not needed.issubset(fixtures_df.columns):
        return default
    played = fixtures_df[fixtures_df["finished"].fillna(False).astype(bool)]
    h = pd.to_numeric(played["team_h_score"], errors="coerce")
    a = pd.to_numeric(played["team_a_score"], errors="coerce")
    ok = h.notna() & a.notna()
    if ok.sum() < MIN_MATCHES_FOR_LEAGUE_AVG:
        return default
    avg = float((h[ok] + a[ok]).sum() / (2 * ok.sum()))
    return avg if avg > 0 else default


def expected_goals_conceded_penalty(xga, max_goals: int = 12) -> np.ndarray:
    """E[floor(GC / 2)] for GC ~ Poisson(xga): the expected points a
    defender/goalkeeper loses from goals conceded (-1 per two goals)."""
    mu = np.clip(np.atleast_1d(np.asarray(xga, dtype=float)), 0.0, None)
    k = np.arange(0, max_goals + 1)
    pmf = poisson.pmf(k[None, :], mu[:, None])
    return (np.floor(k / 2.0)[None, :] * pmf).sum(axis=1)


def expected_save_points(expected_saves, max_saves: int = 20) -> np.ndarray:
    """E[floor(S / 3)] for S ~ Poisson(expected_saves): the expected points
    a goalkeeper earns from saves (+1 per three saves)."""
    mu = np.clip(np.atleast_1d(np.asarray(expected_saves, dtype=float)), 0.0, None)
    s = np.arange(0, max_saves + 1)
    pmf = poisson.pmf(s[None, :], mu[:, None])
    return (np.floor(s / 3.0)[None, :] * pmf).sum(axis=1)


def build_fixture_expectations(fixtures_df: pd.DataFrame, strengths_df: pd.DataFrame, team_map: dict,
                               european_teams: list = None, key_absences: dict = None,
                               league_goals: float = None,
                               home_goal_factor: float = HOME_GOAL_FACTOR) -> pd.DataFrame:
    """One row per (team, upcoming fixture):

      GW, Team, Opponent, Venue, xGF, xGA, P_CS, E_GC_Pen, Att_Mult

    Clean-sheet probability ``P_CS`` is derived directly from the Dixon-Coles
    bivariate score matrix for each fixture rather than independent Poisson.
    """
    cols = ["GW", "Team", "Opponent", "Venue", "xGF", "xGA", "P_CS", "E_GC_Pen", "Att_Mult"]
    lg = league_goals if league_goals is not None else league_goals_per_team_match(fixtures_df)
    eps = 0.01
    rows = []

    for r in iter_fixture_ratings(fixtures_df, strengths_df, team_map, european_teams, key_absences):
        hgf = home_goal_factor
        xgf_home = lg * r["home_lambda"] * r["away_nu"] * hgf
        xgf_away = lg * r["away_lambda"] * r["home_nu"] / hgf

        score_matrix = generate_score_matrix(xgf_home, xgf_away, max_goals=12)
        p_cs_home, p_cs_away = calculate_clean_sheet_probability(score_matrix)

        rows.append({
            "GW": r["gw"], "Team": r["home"], "Opponent": r["away"], "Venue": "H",
            "xGF": xgf_home, "xGA": xgf_away, "P_CS": p_cs_home,
            "Att_Mult": (r["home_lambda"] / max(r["home_lambda_base"], eps)) * r["away_nu"] * hgf,
        })
        rows.append({
            "GW": r["gw"], "Team": r["away"], "Opponent": r["home"], "Venue": "A",
            "xGF": xgf_away, "xGA": xgf_home, "P_CS": p_cs_away,
            "Att_Mult": (r["away_lambda"] / max(r["away_lambda_base"], eps)) * r["home_nu"] / hgf,
        })

    if not rows:
        return pd.DataFrame(columns=cols)

    table = pd.DataFrame(rows)
    table["E_GC_Pen"] = expected_goals_conceded_penalty(table["xGA"].to_numpy())
    return table[cols]


def _shrunk_per90(players_df: pd.DataFrame, total_col: str, exposure_90s: pd.Series,
                  prior_90s: float) -> pd.Series:
    """Per-90 rate shrunk toward the position average."""
    return shrunk_per90_series(players_df[total_col], players_df["Position"], exposure_90s, prior_90s)


def _pair_gw_fixtures(gw_df: pd.DataFrame) -> list[tuple[dict, dict | None]]:
    """Pair home and away rows from `fixture_table` for the same match."""
    records = gw_df.to_dict(orient="records")
    used = set()
    pairs = []

    for i, r_i in enumerate(records):
        if i in used:
            continue
        match_j = None
        for j in range(i + 1, len(records)):
            if j in used:
                continue
            r_j = records[j]
            if r_j.get("Team") == r_i.get("Opponent") and r_j.get("Opponent") == r_i.get("Team"):
                match_j = j
                break
        used.add(i)
        if match_j is not None:
            used.add(match_j)
            r_j = records[match_j]
            if r_j.get("Venue") == "H" and r_i.get("Venue") != "H":
                pairs.append((r_j, r_i))
            else:
                pairs.append((r_i, r_j))
        else:
            pairs.append((r_i, None))
    return pairs


def compute_xpts_matrix(players_df: pd.DataFrame, fixture_table: pd.DataFrame, team_matches: dict,
                        n_gws: int = 8, prior_90s: float = 3.0,
                        tau: float = BONUS_SOFTMAX_TAU):
    """Player x gameweek expected points across all 7 probabilistic components.

    players_df needs: Team, Position (GKP/DEF/MID/FWD), Minutes, xG, xA and
    optionally Chance_of_Playing (0-100), status ('u'/'n' = unavailable),
    bps, saves, yellow_cards, goals_scored, assists, clean_sheets.
    team_matches maps team name -> matches played so far.

    Returns (matrix, gw_numbers): `matrix` has columns xPts_GW1..xPts_GW{n_gws}
    (GW1 = the next gameweek that has fixtures) and the same index as
    players_df; `gw_numbers` lists the real gameweek behind each column.
    """
    out_cols = [f"xPts_GW{k}" for k in range(1, n_gws + 1)]
    result = pd.DataFrame(0.0, index=players_df.index, columns=out_cols)
    if players_df.empty or fixture_table is None or fixture_table.empty:
        return result, []

    gws = sorted(fixture_table["GW"].unique())[:n_gws]

    team = players_df["Team"]
    pos = players_df["Position"]
    minutes = pd.to_numeric(players_df["Minutes"], errors="coerce").fillna(0.0).clip(lower=0.0)

    # --- Minutes layer ------------------------------------------------------
    tm = pd.Series(team_matches, dtype=float)
    fallback_matches = float(tm.median()) if len(tm) else 1.0
    matches = team.map(tm).fillna(fallback_matches).clip(lower=1.0)
    m = (minutes / matches).clip(0.0, 90.0)          # average minutes per team match

    if "Chance_of_Playing" in players_df.columns:
        chance = pd.to_numeric(players_df["Chance_of_Playing"], errors="coerce")
    elif "chance_of_playing_next_round" in players_df.columns:
        chance = pd.to_numeric(players_df["chance_of_playing_next_round"], errors="coerce")
    else:
        chance = pd.Series(np.nan, index=players_df.index)
    avail = (chance / 100.0).clip(0.0, 1.0).fillna(1.0)
    if "status" in players_df.columns:
        avail = avail.mask(players_df["status"].isin(["u", "n"]), 0.0)

    p60 = (avail * (m / STARTER_MINUTES).clip(0.0, 1.0)).to_numpy(dtype=float)
    p_any = (avail * (m / CAMEO_MINUTES).clip(0.0, 1.0)).to_numpy(dtype=float)
    e_min90 = (avail * m / 90.0).to_numpy(dtype=float)
    cond_min90 = np.divide(e_min90, p_any, out=np.zeros_like(e_min90), where=p_any > 0.0)
    p60_cond = np.divide(p60, p_any, out=np.zeros_like(p60), where=p_any > 0.0)

    # --- Player layer -------------------------------------------------------
    exposure = minutes / 90.0
    xg_col = _first_present(players_df, ("xG", "expected_goals"))
    xa_col = _first_present(players_df, ("xA", "expected_assists"))
    xg_vals = players_df[xg_col] if xg_col else pd.Series(0.0, index=players_df.index)
    xa_vals = players_df[xa_col] if xa_col else pd.Series(0.0, index=players_df.index)

    xg90 = shrunk_per90_series(xg_vals, pos, exposure, prior_90s)
    xa90 = shrunk_per90_series(xa_vals, pos, exposure, prior_90s)

    yc_col = _first_present(players_df, ("yellow_cards", "Yellow_Cards"))
    if yc_col is not None:
        yc90 = shrunk_per90_series(players_df[yc_col], pos, exposure, prior_90s).to_numpy(dtype=float)
    else:
        yc90 = np.zeros(len(players_df), dtype=float)

    is_gkp = (pos == "GKP").to_numpy(dtype=bool)
    saves_col = _first_present(players_df, ("saves", "Saves"))
    gkp_save_factor = np.ones(len(players_df), dtype=float)
    if saves_col is not None and np.any(is_gkp):
        gkp_saves = pd.to_numeric(players_df.loc[is_gkp, saves_col], errors="coerce").fillna(0.0)
        if float(gkp_saves.sum()) > 0.0:
            saves90_gkp = shrunk_per90_series(gkp_saves, pos.loc[is_gkp], exposure.loc[is_gkp], prior_90s)
            gkp_mean = float(saves90_gkp.mean())
            if gkp_mean > 0.0:
                gkp_save_factor[is_gkp] = np.clip((saves90_gkp / gkp_mean).to_numpy(dtype=float), 0.6, 1.4)

    goal_w = pos.map(GOAL_POINTS).fillna(0.0).to_numpy(dtype=float)
    cs_w = pos.map(CS_POINTS).fillna(0.0).to_numpy(dtype=float)
    gc_w = pos.map(GC_PENALTY_WEIGHT).fillna(0.0).to_numpy(dtype=float)

    base_attack_value = e_min90 * (xg90.to_numpy(dtype=float) * goal_w + xa90.to_numpy(dtype=float) * ASSIST_POINTS)
    card_penalty_per_fix = CARD_PENALTY_WEIGHT * yc90 * e_min90
    app_pts_per_fix = p_any + p60
    baseline_xbps_cond = compute_baseline_xbps(
        players_df, pos, exposure, cond_min90, p60_cond, prior_90s=prior_90s,
    )
    teams_arr = team.to_numpy()

    # --- Points layer, one gameweek & fixture at a time ---------------------
    for k, gw in enumerate(gws, start=1):
        gw_pts = np.zeros(len(players_df), dtype=float)
        gw_fixtures = fixture_table[fixture_table["GW"] == gw]
        for h_row, a_row in _pair_gw_fixtures(gw_fixtures):
            h_team = h_row["Team"]
            a_team = a_row["Team"] if a_row is not None else h_row.get("Opponent")

            h_mask = teams_arr == h_team
            a_mask = (teams_arr == a_team) if a_team is not None else np.zeros(len(players_df), dtype=bool)

            p_cs_vec = np.zeros(len(players_df), dtype=float)
            att_vec = np.ones(len(players_df), dtype=float)

            # Side H components
            h_xgf = float(h_row.get("xGF", DEFAULT_LEAGUE_GOALS))
            h_xga = float(h_row.get("xGA", DEFAULT_LEAGUE_GOALS))
            h_pcs = float(h_row["P_CS"])
            h_gc = float(h_row["E_GC_Pen"])
            h_att = float(h_row["Att_Mult"])

            if np.any(h_mask):
                p_cs_vec[h_mask] = h_pcs
                att_vec[h_mask] = h_att
                h_save_pts = np.zeros(int(h_mask.sum()), dtype=float)
                h_gkp = is_gkp[h_mask]
                if np.any(h_gkp):
                    exp_saves = h_xga * DEFAULT_SAVES_PER_XGA * gkp_save_factor[h_mask][h_gkp]
                    h_save_pts[h_gkp] = p60[h_mask][h_gkp] * expected_save_points(exp_saves)
                gw_pts[h_mask] += (
                    app_pts_per_fix[h_mask]
                    + h_att * base_attack_value[h_mask]
                    + p60[h_mask] * (cs_w[h_mask] * h_pcs - gc_w[h_mask] * h_gc)
                    + h_save_pts
                    - card_penalty_per_fix[h_mask]
                )

            # Side A components
            if a_row is not None:
                a_xgf = float(a_row.get("xGF", DEFAULT_LEAGUE_GOALS))
                a_xga = float(a_row.get("xGA", DEFAULT_LEAGUE_GOALS))
                a_pcs = float(a_row["P_CS"])
                a_gc = float(a_row["E_GC_Pen"])
                a_att = float(a_row["Att_Mult"])

                if np.any(a_mask):
                    p_cs_vec[a_mask] = a_pcs
                    att_vec[a_mask] = a_att
                    a_save_pts = np.zeros(int(a_mask.sum()), dtype=float)
                    a_gkp = is_gkp[a_mask]
                    if np.any(a_gkp):
                        exp_saves = a_xga * DEFAULT_SAVES_PER_XGA * gkp_save_factor[a_mask][a_gkp]
                        a_save_pts[a_gkp] = p60[a_mask][a_gkp] * expected_save_points(exp_saves)
                    gw_pts[a_mask] += (
                        app_pts_per_fix[a_mask]
                        + a_att * base_attack_value[a_mask]
                        + p60[a_mask] * (cs_w[a_mask] * a_pcs - gc_w[a_mask] * a_gc)
                        + a_save_pts
                        - card_penalty_per_fix[a_mask]
                    )
            else:
                a_xgf = h_xga
                a_pcs = float(np.exp(-h_xgf))

            # Match-level Softmax Bonus Points (3, 2, 1) across all players in match
            match_mask = h_mask | a_mask
            if np.any(match_mask):
                xbps_cond_m, _ = compute_player_xbps_components(
                    players_df.iloc[match_mask], pos.iloc[match_mask], exposure.iloc[match_mask],
                    xg90.iloc[match_mask], xa90.iloc[match_mask],
                    cond_min90[match_mask], p60_cond[match_mask], p_any[match_mask],
                    p_cs_vec[match_mask], att_vec[match_mask],
                    prior_90s=prior_90s, baseline_cond=baseline_xbps_cond[match_mask],
                )
                bonus_pts_m = compute_match_bonus_points(
                    xbps_cond_m, p_any[match_mask], h_mask[match_mask], a_mask[match_mask],
                    h_xgf, h_pcs, a_xgf, a_pcs, tau=tau,
                )
                gw_pts[match_mask] += bonus_pts_m

        result[f"xPts_GW{k}"] = gw_pts

    return result, [int(g) for g in gws]
