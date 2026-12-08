# GEMINI.md - Master Engineering Constitution

## 1. Mission & Core Philosophy
- **Project:** `Football-FPL-Analytics` (Local FPL Decision Engine & Tactical Football Hub).
- **Zero-Blackbox Mandate:** NEVER use third-party pre-calculated point predictions (such as FPL's `ep_next`) as the core engine. Every expected point (`xPts`), fixture difficulty (`FDR`), bonus point (`xBPS`), save point, card penalty, and squad selection MUST be derived mathematically from raw underlying variables (`xG`, `xA`, `xGA`, minutes exposure, Poisson probabilities, Bayesian shrinkage, and MILP optimization).
- **Reference Architecture:** Before modifying any module, consult the specialized blueprints in `docs/`:
  - `docs/MATH_SPECIFICATIONS.md` for exact probabilistic equations and solver constraints.
  - `docs/CODEBASE_AUDIT_AND_FIXES.md` for known bugs and mathematical flaws to resolve.
  - `docs/DATA_PIPELINE_SCHEMA.md` for Parquet schemas and ETL synchronization rules.
  - `docs/UI_UX_DESIGN_SYSTEM.md` for Streamlit layout, visual components, and dark-theme standards.
  - `docs/AGENT_WORKFLOWS.md` for phased execution checklists and testing commands.

## 2. Hardware & Lightweight Environment Constraints
- **Target Hardware:** Linux environment with constrained memory (4 GB RAM) paired with Lite XL editor.
- **Storage Rule:** Serialize all processed datasets to Apache Parquet (`.parquet`) via `pyarrow` inside `data/`. Never introduce heavy background database daemons.
- **Memory Hygiene:** Keep Pandas DataFrames lean by selecting only required columns, casting floats to `float32` where high precision is unnecessary, and calling `gc.collect()` at the end of `app.py` render cycles.
- **ML Efficiency:** Use memory-friendly estimators such as `HistGradientBoostingRegressor` with bounded tree depth (`max_depth <= 5`).

## 3. Software Engineering & Testing Rules
- **Separation of Concerns:** Keep `app.py` strictly focused on UI rendering, session state, and user controls. All mathematical models, data transformations, and chart builders MUST live inside `src/`.
- **Single Source of Truth:** Shared constants, file paths, and color tokens belong exclusively in `src/config.py`.
- **Mandatory Test Gate:** Any modification to mathematical engines (`predictor.py`, `xpts_engine.py`, `custom_xpts.py`, `fpl_solver.py`, `probabilistic_models.py`, `portfolio_theory.py`) MUST include corresponding unit tests in `tests/` and pass `pytest -q` before completion.
