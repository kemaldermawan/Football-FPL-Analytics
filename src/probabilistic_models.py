"""
Probabilistic FPL models: per-90 fixture-contextual expected Bonus Points
(xBPS), Plackett-Luce / Gumbel-Softmax bonus ranking, and bench order utility.
"""
import numpy as np
import pandas as pd

GOAL_BPS = {"GKP": 12.0, "DEF": 12.0, "MID": 18.0, "FWD": 24.0}
ASSIST_BPS = 9.0
CS_BPS = {"GKP": 12.0, "DEF": 12.0, "MID": 0.0, "FWD": 0.0}
APPEARANCE_60_BPS = 6.0
APPEARANCE_SUB_BPS = 3.0

STARTER_MINUTES = 75.0
CAMEO_MINUTES = 25.0
BONUS_SOFTMAX_TAU = 6.0
STARTERS_PER_TEAM = 11.0
DEFAULT_NEUTRAL_XGA = 1.35


def _first_present(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    """Return the first column name from `candidates` that exists in `df`."""
    return next((c for c in candidates if c in df.columns), None)


def shrunk_per90_series(
    values: pd.Series,
    positions: pd.Series,
    exposure_90s: pd.Series,
    prior_90s: float = 3.0,
) -> pd.Series:
    """Shrink per-90 rates toward the positional mean using `prior_90s`
    pseudo-matches so low-minute cameos do not produce extreme rates."""
    totals = pd.to_numeric(values, errors="coerce").fillna(0.0).clip(lower=0.0)
    out = pd.Series(0.0, index=values.index, dtype=float)
    for _, idx in positions.groupby(positions).groups.items():
        tot_exp = float(exposure_90s.loc[idx].sum())
        prior_rate = float(totals.loc[idx].sum()) / tot_exp if tot_exp > 0 else 0.0
        out.loc[idx] = (totals.loc[idx] + prior_rate * prior_90s) / (exposure_90s.loc[idx] + prior_90s)
    return out


def compute_baseline_xbps(
    df: pd.DataFrame,
    positions: pd.Series,
    exposure_90s: pd.Series,
    cond_min90: np.ndarray,
    p60_cond: np.ndarray,
    prior_90s: float = 3.0,
) -> np.ndarray:
    """Compute per-player baseline xBPS (passes, tackles, recoveries, appearance)
    conditional on playing, independent of the specific upcoming fixture."""
    goal_bps_w = positions.map(GOAL_BPS).fillna(18.0).to_numpy(dtype=float)
    cs_bps_w = positions.map(CS_BPS).fillna(0.0).to_numpy(dtype=float)

    bps_col = _first_present(df, ("bps", "BPS"))
    if bps_col is not None:
        raw_bps = pd.to_numeric(df[bps_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    else:
        raw_bps = pd.Series(0.0, index=df.index, dtype=float)

    if bps_col is not None and float(raw_bps.sum()) > 0.0:
        base_bps = raw_bps.copy()
        if {"goals_scored", "assists", "clean_sheets"}.issubset(df.columns):
            g_hist = pd.to_numeric(df["goals_scored"], errors="coerce").fillna(0.0).clip(lower=0.0)
            a_hist = pd.to_numeric(df["assists"], errors="coerce").fillna(0.0).clip(lower=0.0)
            cs_hist = pd.to_numeric(df["clean_sheets"], errors="coerce").fillna(0.0).clip(lower=0.0)
            event_hist = g_hist * goal_bps_w + a_hist * ASSIST_BPS + cs_hist * cs_bps_w
            base_bps = (base_bps - event_hist).clip(lower=0.0)

        baseline_bps90 = shrunk_per90_series(base_bps, positions, exposure_90s, prior_90s).to_numpy(dtype=float)
        return baseline_bps90 * cond_min90
    return APPEARANCE_60_BPS * p60_cond + APPEARANCE_SUB_BPS * (1.0 - p60_cond)


def compute_player_xbps_components(
    df: pd.DataFrame,
    positions: pd.Series,
    exposure_90s: pd.Series,
    xg90: pd.Series,
    xa90: pd.Series,
    cond_min90: np.ndarray,
    p60_cond: np.ndarray,
    p_any: np.ndarray,
    p_cs: np.ndarray | float,
    att_mult: np.ndarray | float,
    prior_90s: float = 3.0,
    baseline_cond: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute conditional (given playing) and unconditional expected raw BPS.

    Combines per-90 baseline BPS (shrunk to position mean, stripped of past
    goal/assist/clean-sheet BPS when available to avoid double counting) with
    fixture-contextual event deltas (+24/18/12 * lambda_G, +9 * lambda_A,
    +12 * P_CS * p60_cond for DEF/GKP).
    """
    goal_bps_w = positions.map(GOAL_BPS).fillna(18.0).to_numpy(dtype=float)
    cs_bps_w = positions.map(CS_BPS).fillna(0.0).to_numpy(dtype=float)

    if baseline_cond is None:
        baseline_cond = compute_baseline_xbps(
            df, positions, exposure_90s, cond_min90, p60_cond, prior_90s=prior_90s,
        )

    lambda_g_cond = np.asarray(xg90, dtype=float) * cond_min90 * np.asarray(att_mult, dtype=float)
    lambda_a_cond = np.asarray(xa90, dtype=float) * cond_min90 * np.asarray(att_mult, dtype=float)

    xbps_cond = (
        baseline_cond
        + goal_bps_w * lambda_g_cond
        + ASSIST_BPS * lambda_a_cond
        + cs_bps_w * np.asarray(p_cs, dtype=float) * p60_cond
    )
    xbps_cond = np.where(p_any > 0.0, xbps_cond, 0.0)
    xbps_expected = p_any * xbps_cond
    return xbps_cond, xbps_expected


def rank_bonus_points_softmax(
    xbps: np.ndarray,
    weights: np.ndarray | None = None,
    tau: float = BONUS_SOFTMAX_TAU,
) -> np.ndarray:
    """Exact Plackett-Luce / Gumbel-Softmax Top-3 bonus point expectation (3, 2, 1)
    across competitors in a single match.

    Uses ``a_i = weight_i * exp(xBPS_i / tau)`` so unavailable/bench players
    with low participation probability do not distort the bonus pool.
    """
    scores = np.asarray(xbps, dtype=float)
    n = scores.shape[0]
    if n == 0:
        return np.zeros(0, dtype=float)

    w = np.ones(n, dtype=float) if weights is None else np.clip(np.asarray(weights, dtype=float), 0.0, None)
    active = (w > 1e-12) & np.isfinite(scores)
    out = np.zeros(n, dtype=float)
    if not np.any(active):
        return out

    s_act = scores[active]
    w_act = w[active]
    scale = max(float(tau), 1e-6)
    shifted = np.clip((s_act - np.max(s_act)) / scale, -500.0, 0.0)
    a = w_act * np.exp(shifted)
    total_z = float(a.sum())
    if total_z <= 0.0 or not np.isfinite(total_z):
        return out

    p1 = a / total_z
    if a.size == 1:
        out[active] = 3.0 * p1
        return out

    denom_k = total_z - a
    ratio_k = np.where(denom_k > 1e-12, p1 / denom_k, 0.0)
    p2 = a * (float(ratio_k.sum()) - ratio_k)

    if a.size == 2:
        out[active] = 3.0 * p1 + 2.0 * p2
        return out

    m_mat = np.where(denom_k[:, None] > 1e-12, p1[:, None] * a[None, :] / denom_k[:, None], 0.0)
    np.fill_diagonal(m_mat, 0.0)
    denom_kl = total_z - a[:, None] - a[None, :]
    r_mat = np.where(denom_kl > 1e-12, m_mat / denom_kl, 0.0)
    np.fill_diagonal(r_mat, 0.0)
    p3 = np.clip(a * (float(r_mat.sum()) - r_mat.sum(axis=1) - r_mat.sum(axis=0)), 0.0, 1.0)

    out[active] = 3.0 * p1 + 2.0 * p2 + 1.0 * p3
    return out


def _virtual_team_starters(
    missing_slots: float,
    xgf: float,
    p_cs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize average starter slots when a dataset contains fewer than 11
    projected starters for a club (e.g., filtered UI views or partial tests)."""
    if missing_slots <= 1e-6:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    n_virt = int(np.ceil(missing_slots))
    per_slot_weight = missing_slots / n_virt
    # Average PL starter: ~10 baseline BPS + share of team attacking & CS BPS
    virt_xbps = (
        10.0
        + (18.0 * float(xgf) + ASSIST_BPS * 0.85 * float(xgf)) / STARTERS_PER_TEAM
        + (5.0 / STARTERS_PER_TEAM) * 12.0 * float(p_cs)
    )
    return np.full(n_virt, virt_xbps, dtype=float), np.full(n_virt, per_slot_weight, dtype=float)


def compute_match_bonus_points(
    xbps_cond: np.ndarray,
    p_any: np.ndarray,
    home_mask: np.ndarray,
    away_mask: np.ndarray | None,
    xgf_home: float,
    p_cs_home: float,
    xgf_away: float = DEFAULT_NEUTRAL_XGA,
    p_cs_away: float = float(np.exp(-DEFAULT_NEUTRAL_XGA)),
    tau: float = BONUS_SOFTMAX_TAU,
) -> np.ndarray:
    """Rank projected xBPS across all projected starters in a single fixture
    (padding missing starter slots up to 11 per side) via Plackett-Luce softmax."""
    h_idx = np.where(home_mask)[0]
    a_idx = np.where(away_mask)[0] if away_mask is not None else np.zeros(0, dtype=int)
    real_idx = np.concatenate([h_idx, a_idx])
    if real_idx.size == 0:
        return np.zeros(0, dtype=float)

    real_xbps = xbps_cond[real_idx]
    real_w = p_any[real_idx]

    sum_h = float(p_any[h_idx].sum()) if h_idx.size > 0 else 0.0
    sum_a = float(p_any[a_idx].sum()) if a_idx.size > 0 else 0.0

    vh_xbps, vh_w = _virtual_team_starters(max(0.0, STARTERS_PER_TEAM - sum_h), xgf_home, p_cs_home)
    va_xbps, va_w = _virtual_team_starters(max(0.0, STARTERS_PER_TEAM - sum_a), xgf_away, p_cs_away)

    all_xbps = np.concatenate([real_xbps, vh_xbps, va_xbps])
    all_w = np.concatenate([real_w, vh_w, va_w])
    all_bonus = rank_bonus_points_softmax(all_xbps, all_w, tau=tau)

    out = np.zeros(xbps_cond.shape[0], dtype=float)
    out[real_idx] = all_bonus[: real_idx.size]
    return out


def calculate_expected_bps(
    df: pd.DataFrame,
    fixture_context: pd.DataFrame | None = None,
    team_matches: dict | None = None,
    prior_90s: float = 3.0,
    tau: float = BONUS_SOFTMAX_TAU,
) -> pd.DataFrame:
    """Calculate per-90 fixture-contextual xBPS and Softmax Bonus Points (0-3).

    Fixes the season-cumulative bug by normalizing xG, xA, and BPS to per-90
    rates and integrating actual fixture context (xGF, xGA, Att_Mult, and
    Dixon-Coles P_CS) instead of static 25% clean-sheet constants.
    """
    eval_df = df.copy()
    if eval_df.empty:
        eval_df["Proj_xBPS"] = pd.Series(dtype=float)
        eval_df["Proj_Bonus_Points"] = pd.Series(dtype=float)
        return eval_df

    pos_col = _first_present(eval_df, ("Position", "position_name"))
    positions = eval_df[pos_col].fillna("MID") if pos_col else pd.Series("MID", index=eval_df.index)

    team_col = _first_present(eval_df, ("Team", "team_name"))
    teams = eval_df[team_col].fillna("") if team_col else pd.Series("", index=eval_df.index)

    min_col = _first_present(eval_df, ("Minutes", "minutes"))
    minutes = (
        pd.to_numeric(eval_df[min_col], errors="coerce").fillna(0.0).clip(lower=0.0)
        if min_col else pd.Series(0.0, index=eval_df.index)
    )

    xg_col = _first_present(eval_df, ("xG", "expected_goals"))
    xg_vals = (
        pd.to_numeric(eval_df[xg_col], errors="coerce").fillna(0.0).clip(lower=0.0)
        if xg_col else pd.Series(0.0, index=eval_df.index)
    )

    xa_col = _first_present(eval_df, ("xA", "expected_assists"))
    xa_vals = (
        pd.to_numeric(eval_df[xa_col], errors="coerce").fillna(0.0).clip(lower=0.0)
        if xa_col else pd.Series(0.0, index=eval_df.index)
    )

    if "expected_goals" not in eval_df.columns:
        eval_df["expected_goals"] = xg_vals
    if "expected_assists" not in eval_df.columns:
        eval_df["expected_assists"] = xa_vals

    # Estimate per-match minutes without leaking season totals as single-match stats
    if team_matches:
        tm = pd.Series(team_matches, dtype=float)
        fallback_matches = float(tm.median()) if len(tm) else 1.0
        matches = teams.map(tm).fillna(fallback_matches).clip(lower=1.0)
        m = (minutes / matches).clip(0.0, 90.0)
    elif "rolling_minutes_per_match" in eval_df.columns:
        m = pd.to_numeric(eval_df["rolling_minutes_per_match"], errors="coerce").fillna(0.0).clip(0.0, 90.0)
    else:
        max_mins = float(minutes.max()) if len(minutes) else 0.0
        est_matches = max(round(max_mins / 90.0), 1.0) if max_mins > 90.0 else 1.0
        m = (minutes / est_matches).clip(0.0, 90.0)

    chance_col = _first_present(eval_df, ("Chance_of_Playing", "chance_of_playing_next_round"))
    if chance_col:
        avail = (pd.to_numeric(eval_df[chance_col], errors="coerce") / 100.0).clip(0.0, 1.0).fillna(1.0)
    else:
        avail = pd.Series(1.0, index=eval_df.index)
    if "status" in eval_df.columns:
        avail = avail.mask(eval_df["status"].isin(["u", "n"]), 0.0)

    p60 = (avail * (m / STARTER_MINUTES).clip(0.0, 1.0)).to_numpy(dtype=float)
    p_any = (avail * (m / CAMEO_MINUTES).clip(0.0, 1.0)).to_numpy(dtype=float)
    e_min90 = (avail * m / 90.0).to_numpy(dtype=float)
    cond_min90 = np.divide(e_min90, p_any, out=np.zeros_like(e_min90), where=p_any > 0.0)
    p60_cond = np.divide(p60, p_any, out=np.zeros_like(p60), where=p_any > 0.0)

    exposure_90s = minutes / 90.0
    xg90 = shrunk_per90_series(xg_vals, positions, exposure_90s, prior_90s)
    xa90 = shrunk_per90_series(xa_vals, positions, exposure_90s, prior_90s)

    # Resolve fixture context (P_CS, Att_Mult, xGF)
    next_fx = None
    if fixture_context is not None and not fixture_context.empty and "Team" in fixture_context.columns:
        fx = fixture_context.copy()
        if "GW" in fx.columns:
            next_gw = fx["GW"].min()
            fx = fx[fx["GW"] == next_gw]
        next_fx = fx.drop_duplicates("Team").set_index("Team")

    if next_fx is not None:
        p_cs = teams.map(next_fx["P_CS"]).fillna(float(np.exp(-DEFAULT_NEUTRAL_XGA))).to_numpy(dtype=float)
        att_mult = teams.map(next_fx["Att_Mult"]).fillna(1.0).to_numpy(dtype=float) if "Att_Mult" in next_fx.columns else np.ones(len(eval_df))
        xgf_team = teams.map(next_fx["xGF"]).fillna(DEFAULT_NEUTRAL_XGA).to_numpy(dtype=float) if "xGF" in next_fx.columns else np.full(len(eval_df), DEFAULT_NEUTRAL_XGA)
    else:
        if "P_CS" in eval_df.columns:
            p_cs = pd.to_numeric(eval_df["P_CS"], errors="coerce").fillna(float(np.exp(-DEFAULT_NEUTRAL_XGA))).to_numpy(dtype=float)
        elif "expected_goals_conceded" in eval_df.columns:
            xgc = pd.to_numeric(eval_df["expected_goals_conceded"], errors="coerce").fillna(0.0).clip(lower=0.0)
            xgc90 = np.where(exposure_90s > 0.0, xgc / exposure_90s.replace(0.0, np.nan), DEFAULT_NEUTRAL_XGA)
            xgc90 = pd.Series(xgc90, index=eval_df.index).fillna(DEFAULT_NEUTRAL_XGA).to_numpy(dtype=float)
            p_cs = np.exp(-xgc90)
        else:
            p_cs = np.full(len(eval_df), float(np.exp(-DEFAULT_NEUTRAL_XGA)), dtype=float)

        att_mult = (
            pd.to_numeric(eval_df["Att_Mult"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
            if "Att_Mult" in eval_df.columns else np.ones(len(eval_df), dtype=float)
        )
        xgf_team = (
            pd.to_numeric(eval_df["xGF"], errors="coerce").fillna(DEFAULT_NEUTRAL_XGA).to_numpy(dtype=float)
            if "xGF" in eval_df.columns else np.full(len(eval_df), DEFAULT_NEUTRAL_XGA, dtype=float)
        )

    xbps_cond, xbps_expected = compute_player_xbps_components(
        eval_df, positions, exposure_90s, xg90, xa90,
        cond_min90, p60_cond, p_any, p_cs, att_mult, prior_90s=prior_90s,
    )
    eval_df["Proj_xBPS"] = np.round(xbps_expected, 2)

    bonus_pts = np.zeros(len(eval_df), dtype=float)
    teams_arr = teams.to_numpy()
    if next_fx is not None and "Opponent" in next_fx.columns:
        seen_teams = set()
        for t_name, row in next_fx.iterrows():
            if t_name in seen_teams:
                continue
            opp_name = row["Opponent"]
            seen_teams.add(t_name)
            seen_teams.add(opp_name)

            h_mask = teams_arr == t_name
            a_mask = teams_arr == opp_name
            xgf_h = float(row["xGF"]) if "xGF" in row else DEFAULT_NEUTRAL_XGA
            pcs_h = float(row["P_CS"])
            if opp_name in next_fx.index:
                opp_row = next_fx.loc[opp_name]
                xgf_a = float(opp_row["xGF"]) if "xGF" in opp_row else DEFAULT_NEUTRAL_XGA
                pcs_a = float(opp_row["P_CS"])
            else:
                xgf_a = float(row["xGA"]) if "xGA" in row else DEFAULT_NEUTRAL_XGA
                pcs_a = float(np.exp(-xgf_h))

            bonus_pts += compute_match_bonus_points(
                xbps_cond, p_any, h_mask, a_mask,
                xgf_h, pcs_h, xgf_a, pcs_a, tau=tau,
            )
    else:
        for t_name in pd.unique(teams_arr):
            t_mask = teams_arr == t_name
            t_xgf = float(np.mean(xgf_team[t_mask])) if np.any(t_mask) else DEFAULT_NEUTRAL_XGA
            t_pcs = float(np.mean(p_cs[t_mask])) if np.any(t_mask) else float(np.exp(-DEFAULT_NEUTRAL_XGA))
            bonus_pts += compute_match_bonus_points(
                xbps_cond, p_any, t_mask, None,
                t_xgf, t_pcs, DEFAULT_NEUTRAL_XGA, float(np.exp(-DEFAULT_NEUTRAL_XGA)), tau=tau,
            )

    eval_df["Proj_Bonus_Points"] = np.round(bonus_pts, 2)
    return eval_df


def optimize_bench_order(squad_df, target_metric="ep_next"):
    """
    Mengurutkan prioritas pemain cadangan berdasarkan ekspektasi poin dan probabilitas bermain.
    """
    bench_df = squad_df.copy()

    if "chance_of_playing_next_round" not in bench_df.columns:
        bench_df["chance_of_playing_next_round"] = 100.0

    if target_metric not in bench_df.columns:
        bench_df[target_metric] = 0.0

    bench_df["chance_of_playing"] = pd.to_numeric(bench_df["chance_of_playing_next_round"], errors="coerce").fillna(100.0)
    bench_df[target_metric] = pd.to_numeric(bench_df[target_metric], errors="coerce").fillna(0.0)

    bench_df["Utility_Score"] = bench_df[target_metric] * (bench_df["chance_of_playing"] / 100.0)

    gkp_bench = bench_df[bench_df["Position"] == "GKP"].sort_values("Utility_Score", ascending=False)
    outfield_bench = bench_df[bench_df["Position"] != "GKP"].sort_values("Utility_Score", ascending=False)

    return gkp_bench, outfield_bench
