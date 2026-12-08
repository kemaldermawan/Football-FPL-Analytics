# DATA_PIPELINE_SCHEMA.md

## 1. Local Parquet Storage Contract (`data/`)
All files must be written with `engine="pyarrow"` and `index=False`.

| File Path Constant | Filename | Source | Primary Key | Required Columns |
| :--- | :--- | :--- | :--- | :--- |
| `PATH_FPL_STATIC` | `fpl_static.parquet` | FPL `bootstrap-static` | `id` | `id`, `first_name`, `second_name`, `web_name`, `team`, `team_name`, `element_type`, `position_name`, `now_cost`, `total_points`, `event_points`, `ep_next`, `form`, `minutes`, `starts`, `status`, `chance_of_playing_next_round`, `goals_scored`, `assists`, `clean_sheets`, `goals_conceded`, `saves`, `yellow_cards`, `red_cards`, `bps`, `influence`, `creativity`, `threat`, `ict_index`, `expected_goals`, `expected_assists`, `expected_goal_involvements`, `expected_goals_conceded`, `cost_change_event`, `cost_change_start`, `selected_by_percent`, `transfers_in_event`, `transfers_out_event`, `news` |
| `PATH_FPL_FIXTURES` | `fpl_fixtures.parquet` | FPL `fixtures` | `id` | `id`, `event`, `finished`, `kickoff_time`, `team_h`, `team_a`, `team_h_score`, `team_a_score`, `team_h_difficulty`, `team_a_difficulty`, `stats` |
| `PATH_FPL_TEAMS` | `fpl_teams.parquet` | FPL `bootstrap-static` | `id` | `id`, `name`, `short_name`, `strength`, `strength_overall_home`, `strength_overall_away`, `strength_attack_home`, `strength_attack_away`, `strength_defence_home`, `strength_defence_away` |
| `PATH_EVENT_RAW` | `epl_raw.parquet` | Understat (`soccerdata`) | `(match_id, id)` | `match_id`, `date`, `team`, `h_a`, `player`, `X`, `Y`, `xG`, `result`, `situation`, `shotType`, `lastAction` |
| `PATH_ADVANCED_STATS` | `advanced_fbref_stats.parquet` | FBref (`soccerdata`) | `(team, player)` | `Player`, `Team`, `Position`, `Matches_90s`, `goals`, `assists`, `xg`, `xa`, `npxg`, `progressive_passes`, `progressive_carries`, `passes_completed`, `tackles`, `interceptions` |
| `PATH_TEAM_FORM` | `team_rolling_form.parquet` | Derived from `epl_raw` | `Team` | `Team`, `Matches_Counted`, `Rolling_xG`, `Rolling_xGA`, `Rolling_xG_Diff` |
| `PATH_PLAYER_HISTORY` | `fpl_player_history.parquet` | FPL `element-summary/{id}` | `(element, round)` | `element`, `round`, `opponent_team`, `was_home`, `total_points`, `minutes`, `goals_scored`, `assists`, `clean_sheets`, `saves`, `bps`, `expected_goals`, `expected_assists`, `expected_goals_conceded`, `value` |

## 2. ETL Resilience Rules (`update_engine.py`)
- **Rate-Limit Protection:** When fetching `element-summary/{id}` for top active players (e.g., players with `minutes > 0`), use `requests.Session()` with connection pooling, `time.sleep(0.15)` jitter, and incremental caching so already-finished gameweeks are not re-fetched.
- **Name Normalization Map:** Maintain an explicit dictionary in `src/config.py` mapping Understat/FBref club names (e.g., `"Manchester United"`, `"Wolverhampton Wanderers"`, `"Nottingham Forest"`) to official FPL `teams_df["name"]` (`"Man Utd"`, `"Wolves"`, `"Nott'm Forest"`).
