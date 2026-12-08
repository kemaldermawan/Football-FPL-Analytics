# UI_UX_DESIGN_SYSTEM.md

## 1. Visual Design Tokens (`src/config.py`)
- **Canvas & Surfaces:**
  - App Background: `#12151c` (`COLOR_BG`)
  - Elevated Card / Sidebar Surface: `#1a1e28` (`COLOR_PANEL`)
  - Pitch / Chart Canvas: `#1d2129` (`COLOR_PITCH`)
  - Subtle Borders: `1px solid #2a2f3a`
- **Typography & Hierarchy:**
  - Primary Text: `#e8eaf0` (`COLOR_TEXT`)
  - Secondary / Muted Labels: `#8b93a3` (`COLOR_MUTED`)
  - Monospace alignment for all numeric columns (`tabular-nums`).
- **Semantic Accents:**
  - Primary Action / Active Tab: `#4f8cf0` (`COLOR_ACCENT`)
  - Positive Edge / Goals / Easy FDR: `#3fb27f` (`COLOR_POSITIVE`)
  - Negative Delta / Risk / Brutal FDR: `#e2685f` (`COLOR_NEGATIVE`)
  - Captaincy / DGW Highlight / Gold Badge: `#e0b04f` (`COLOR_GOLD`)

## 2. Mandatory UI/UX Upgrades (`app.py` & `src/visuals.py`)
1. **Tactical Football Pitch Visualizer (`render_squad_pitch`):**
   - In `tab_milp` and `tab_horizon`, render the optimal Starting XI on a visual dark-slate football pitch (`mplsoccer` vertical pitch or responsive HTML/CSS pitch grid) grouped by formation rows (`GKP`, `DEF`, `MID`, `FWD`), displaying player shirt/club color badge, name, `(C)` / `(VC)` armbands, cost, and projected `xPts`, with a dedicated 4-slot horizontal bench strip below the pitch.
2. **Player `xPts` Component Decomposition Drawer:**
   - Add an interactive player inspector (`st.selectbox` or row selection) rendering a horizontal stacked bar or waterfall chart (`Altair`) breaking down exact expected points into `Appearance`, `Goals`, `Assists`, `Clean Sheet`, `Bonus (xBPS)`, `Saves`, and `GC/Card Penalty`.
3. **Interactive Multi-Player Comparison Radar:**
   - Upgrade `create_pizza_chart()` in `src/visuals.py` to support overlaying 2 to 3 selected players on normalized positional percentiles (`xG/90`, `xA/90`, `xBPS/90`, `VORP`, `Proj_xPts`, `Minutes Security`).
4. **Live Premier League Table with Form Pills (`tab_standings`):**
   - Display real computed standings from `fpl_fixtures.parquet` including `Pos`, `Team` (club-tinted), `P`, `W`, `D`, `L`, `GF`, `GA`, `GD`, `Pts`, `xGD` (if available), and visual last-5 form indicators (`W/D/L`).
5. **Ergonomic Layout & Zero-Friction Flow:**
   - Auto-compute `matrix_results` and `xpts_df` via `@st.cache_data` helper functions so downstream tabs (`MILP Squad Optimizer`, `Multi-Horizon Planner`, `Stochastic Chip Evaluator`, `Tactical Ops`) NEVER display warnings telling the user to visit another tab first.
