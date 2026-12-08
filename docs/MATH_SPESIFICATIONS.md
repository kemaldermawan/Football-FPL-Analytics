# MATH_SPECIFICATIONS.md

## 1. Time-Decayed Dixon-Coles Team Strength Model (`src/predictor.py`)
- **Objective:** Estimate team attack strength ($\alpha_i$) and defense vulnerability ($\beta_i$) without relying on static preseason ratings once sufficient matches are played.
- **Exponential Time Decay:** Weight each finished match $m$ played $\Delta t_m$ days ago by:
  $$w_m = \exp(-\xi \cdot \Delta t_m), \quad \xi \approx 0.0065 \text{ (half-life } \approx 106 \text{ days)}$$
- **Empirical Bayes Shrinkage:** Blend observed weighted goal/xG rates with FPL initial priors using effective sample size $n_{\text{eff}} = \sum w_m$ and prior weight $k = 6.0$:
  $$\hat{\alpha}_i = \frac{n_{\text{eff}} \cdot \alpha_{i,\text{obs}} + k \cdot \alpha_{i,\text{prior}}}{n_{\text{eff}} + k}$$
- **Bivariate Low-Score Correction:** Apply Dixon-Coles $\tau(x, y)$ adjustment for scorelines $(0,0), (1,0), (0,1), (1,1)$ with $\rho \in [-0.15, -0.05]$ estimated via maximum likelihood on recent league results.

## 2. Full-Component Per-Gameweek `xPts` Engine (`src/xpts_engine.py`)
For player $i$ in gameweek $t$ across fixtures $f \in F_{team(i), t}$, expected points MUST be computed as the sum of seven explicit probabilistic components:
$$E[\text{Pts}_{i,t}] = \sum_{f \in F} \Big( E[\text{App}_{i,f}] + E[\text{Goal}_{i,f}] + E[\text{Assist}_{i,f}] + E[\text{CS}_{i,f}] - E[\text{GC}_{i,f}] + E[\text{Saves}_{i,f}] + E[\text{Bonus}_{i,f}] - E[\text{Cards}_{i,f}] \Big)$$

1. **Playing Time Probability ($P_{\text{any}}, P_{60}$):**
   - Model minutes distribution using availability probability $p_{\text{avail}}$ (`Chance_of_Playing / 100`) and rolling 5-match average minutes $\bar{m}_5$:
   - $E[\text{App}_{i,f}] = 1 \cdot P_{\text{any}} + 1 \cdot P_{60}$.
2. **Attacking Returns ($E[\text{Goal}], E[\text{Assist}]$):**
   - Shrink player per-90 `xG` and `xA` toward positional priors (`prior_90s = 3.0`), modulated by team fixture attacking multiplier $\text{Att\_Mult}_f$:
   - $\lambda_{G,i,f} = \text{xG90}_{\text{shrunk}} \cdot \frac{E[\text{Mins}_{i,f}]}{90} \cdot \text{Att\_Mult}_f$
   - $\lambda_{A,i,f} = \text{xA90}_{\text{shrunk}} \cdot \frac{E[\text{Mins}_{i,f}]}{90} \cdot \text{Att\_Mult}_f$
   - $E[\text{Goal}_{i,f}] = w_{\text{goal}}(\text{pos}_i) \cdot \lambda_{G,i,f}$, where $w_{\text{goal}} = \{ \text{GKP}:6, \text{DEF}:6, \text{MID}:5, \text{FWD}:4 \}$.
3. **Clean Sheet & Goals Conceded ($E[\text{CS}], E[\text{GC}]$):**
   - Derived directly from opponent expected goals $\mu_{\text{opp},f}$ in the Dixon-Coles score matrix:
   - $P(\text{CS}_f) = \sum_{h=0}^{M} P_{\text{DC}}(H=h, A=0)$ (for home team).
   - $E[\text{GC\_Pen}_{i,f}] = w_{\text{gc}}(\text{pos}_i) \cdot \sum_{k=0}^{12} \lfloor k/2 \rfloor \cdot \text{Poisson}(k; \mu_{\text{opp},f})$.
4. **Goalkeeper Save Points ($E[\text{Saves}]$):**
   - Estimate expected shots on target faced $\lambda_{\text{SoT},f} \propto \mu_{\text{opp},f} \cdot \text{SaveRate}_{\text{GKP}}$:
   - $E[\text{Saves}_{i,f}] = P_{60} \cdot \sum_{s=0}^{15} \lfloor s/3 \rfloor \cdot \text{Poisson}(s; \lambda_{\text{SoT},f})$.
5. **Fixture-Contextual Expected Bonus ($E[\text{Bonus}]$):**
   - Compute expected raw BPS per fixture from per-90 baseline BPS (`bps / (minutes/90)` shrunk to position mean) plus event-driven BPS deltas ($+24\lambda_G$ for FWD, $+18\lambda_G$ for MID, $+12\lambda_G$ for DEF/GKP, $+9\lambda_A$, $+12 P(\text{CS})$ for DEF/GKP).
   - Rank expected BPS across all 22 projected starters in fixture $f$ using a Gumbel/Softmax rank probability model to assign $3, 2, 1$ bonus points.
6. **Disciplinary Card Penalty ($E[\text{Cards}]$):**
   - Empirical per-90 yellow card rate $\lambda_{YC,i}$ multiplied by expected minutes share: $-1.0 \cdot \lambda_{YC,i} \cdot \frac{E[\text{Mins}_{i,f}]}{90}$.

## 3. Starting XI + Captaincy MILP Optimization (`src/fpl_solver.py`)
- **Decision Variables per Player $i$:**
  - $x_i \in \{0, 1\}$: Selected in 15-man squad.
  - $s_i \in \{0, 1\}$: Selected in Starting XI.
  - $c_i \in \{0, 1\}$: Selected as Captain (receives `2x` points).
- **Coupling & Formation Constraints:**
  - $c_i \le s_i \le x_i \quad \forall i$
  - $\sum_i x_i = 15$, $\sum_i s_i = 11$, $\sum_i c_i = 1$
  - Squad quotas: $\text{GKP}=2, \text{DEF}=5, \text{MID}=5, \text{FWD}=3$
  - Valid Starting XI formation: $s_{\text{GKP}} = 1$, $3 \le s_{\text{DEF}} \le 5$, $2 \le s_{\text{MID}} \le 5$, $1 \le s_{\text{FWD}} \le 3$
  - Club limit: $\sum_{i \in \text{club } k} x_i \le 3$
- **Objective Function:**
  $$\max \sum_i \text{xPts}_i \cdot \Big( s_i + c_i + w_{\text{bench}} (x_i - s_i) \Big), \quad w_{\text{bench}} = 0.08$$

## 4. Markowitz Squad Covariance Risk (`src/portfolio_theory.py`)
- Replace flat club-count squared penalties with a $15 \times 15$ covariance matrix $\Sigma$ over projected player returns:
  - **Same-Club Defensive Pair ($i, j \in \text{DEF/GKP}$):** Positive clean-sheet covariance $\text{Cov}(i, j) = \text{CS\_Pts}_i \cdot \text{CS\_Pts}_j \cdot P(\text{CS})(1 - P(\text{CS}))$.
  - **Opposing Attacker vs. Defender in Same Fixture:** Negative correlation $\rho = -0.35$.
  - **Portfolio Variance:** $\sigma_p^2 = \mathbf{s}^T \Sigma \mathbf{s}$ for the Starting XI vector $\mathbf{s}$, reporting both expected return $\mu_p$ and Sharpe-like risk-adjusted score $\mu_p - \lambda \sigma_p$.
