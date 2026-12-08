# AGENT_WORKFLOWS.md

## Phase 1: Codebase Hygiene & Live Data Automation
Run this prompt first in Gemini CLI to clean technical debt and connect real 2026/2027 data:
> `@GEMINI.md @docs/CODEBASE_AUDIT_AND_FIXES.md @docs/DATA_PIPELINE_SCHEMA.md Clean up duplicate blocks in src/config.py and duplicate imports in app.py. Refactor update_engine.py to dynamically detect the active 2026/2027 season, compute true match-paired Rolling_xGA, and store player gameweek history. Update src/fetcher.py to read local Parquet files first with live API fallback, and replace the hardcoded table in tab_standings of app.py with live standings computed from fpl_fixtures.parquet.`

## Phase 2: First-Principles Mathematical Engine Upgrade
Run this prompt second to upgrade all probabilistic calculations:
> `@GEMINI.md @docs/MATH_SPECIFICATIONS.md @src/predictor.py @src/xpts_engine.py @src/probabilistic_models.py Implement time-decayed Dixon-Coles team strengths in src/predictor.py. Upgrade compute_xpts_matrix() in src/xpts_engine.py to integrate per-fixture expected bonus points (xBPS ranked via softmax), goalkeeper save points, and yellow-card penalties without static clean-sheet constants. Update tests/ and run pytest -q.`

## Phase 3: MILP Solver, Portfolio Covariance & Leak-Free ML
Run this prompt third to upgrade optimization and risk modeling:
> `@GEMINI.md @docs/MATH_SPECIFICATIONS.md @src/fpl_solver.py @src/portfolio_theory.py @src/ml_engine.py @src/risk_engine.py Upgrade optimize_squad() to jointly optimize Starting XI (11), Captain (2x), and weighted Bench (0.08) with valid FPL formation constraints. Fix the free-transfer banking linearization in optimize_squad_multi_horizon(). Replace club-count penalties in src/portfolio_theory.py with a true player return covariance matrix, and refactor src/ml_engine.py to train leak-free next-GW projections. Verify all changes with pytest -q.`

## Phase 4: Dashboard UI/UX & Pitch Visualizer Upgrade
Run this prompt fourth to elevate the visual experience:
> `@GEMINI.md @docs/UI_UX_DESIGN_SYSTEM.md @app.py @src/visuals.py Cache the Dixon-Coles and xPts pipeline at the top of the FPL module so all tabs work immediately without manual tab-switching dependencies. Add a visual tactical pitch formation view for the MILP Starting XI and Bench, a player xPts component breakdown chart, and a multi-player percentile comparison radar in src/visuals.py.`
