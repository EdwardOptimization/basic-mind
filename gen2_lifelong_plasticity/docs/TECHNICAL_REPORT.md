# Technical Report: Coordinate-Equivariant Fast-Weight Plasticity & Zero-Cache Wake-Sleep Consolidation

## 1. Problem Formulation: Why External Safety Guards & Online SGD Fail

External monotonic half-space safety filters (e.g., `LHBMCoreV2`) excel when an agent already possesses an adequate policy and only needs to avoid forbidden regions. In continuous physical contact, however, regime shifts—such as **motor strength decay**, **75° actuator cross-mixing**, **eccentric 3D payloads**, **fragile glass crush limits (`~5 N`)**, and **high-friction heavy blocks**—require *synthesizing new continuous motor torques* in real time.

On the **2-DoF Planar Contact Crucible** (`prototype1_crucible_results.json`, 5 seeds):
- `FrozenSlowBase`: `22.8%` all-regime success (`68.0%` fragile crush)
- `LHBMCoreV2_Halfspace`: `24.0%` all-regime success (`82.0%` fragile crush) — half-space pruning cannot invent missing compensation torques
- `OnlineAdam_Full`: `34.4%` (`98.0%` fragile crush, `10.0%` forgetting)
- `OnlineLoRA_Rank4`: `16.0%` (`100.0%` fragile crush, `54.0%` catastrophic forgetting)
- `Proto1_DendriticPlasticity_Full`: `93.2%` (`10.0%` fragile crush, `3.0%` forgetting)

To eliminate all task-coordinate heuristics and memory-table crutches present in Phase 1, **Phase 2–3 (Prototypes 5–9)** moved to a coupled **3-DoF MuJoCo Spatial Crucible** under four strict AST-enforced Anti-Crutch Bans.

---

## 2. Mathematical Architecture of Prototype 9 (`prototype9_grand_slam.py`, 495 Lines)

### 2.1 Self-Supervised Nominal Dynamics & Gravity/Bias Compensation
Trained strictly on Nominal episodes (zero OOD physics labels):
1. `SpatialSlowBaseMLP`: Maps `(prop_t [21D], vis_t [16D]) -> h_t [64D] -> u_base [3D]`.
2. `NominalJacobianNet`: Regresses motor-babbling transitions $(q_t, \dot{q}_t, u_t) \mapsto \ddot{y}_t \approx J_{\text{nom}}(q_t) u_t + b_{\text{nom}}(q_t)$.
   - Yields $O(3)$-equivariant damped gravity/bias feedforward:
     $$u_{\text{grav}} = -\operatorname{clip}_{L_2}\!\left(J_{\text{nom}}^\top (J_{\text{nom}} J_{\text{nom}}^\top + \lambda_J^2 I)^{-1} b_{\text{nom}}\right).$$
3. `TwinSensoryPredictor` & `EpistemicNoveltyHead`: Ensemble forward velocity predictor producing reference velocity $\hat{v}_{\text{ref}} = \operatorname{clip}_{L_2}(f_{\text{twin}}(p_t, u_{\text{base}}))$ (zero `y_err_next` waypoint usage!) and parametric epistemic uncertainty.

### 2.2 Mechanical Impedance Surprise & Radial Velocity Governor
Let $\hat{d} = \hat{v}_{\text{ref}} / \max(\|\hat{v}_{\text{ref}}\|, 10^{-6})$. All engagement signals are strictly $O(3)$-invariant inner products and norms:
$$z_{\text{imp}} = \frac{\max\!\left(0,\; \hat{d}^\top(J_{\text{nom}} u_t + b_{\text{nom}}) - \hat{d}^\top \ddot{y}_t\right)}{10}, \qquad z_{\text{stl}} = \frac{\|u_t - u_{\text{grav}}\|}{6}\,\max\!\left(0,\; 1 - \frac{\hat{d}^\top \dot{y}_t}{0.06}\right)$$
(gated by $\|\dot{y}_t\| < 0.09$). Engagement progression is:
$$s_{\text{eng}} = \operatorname{clip}\!\left(\max\!\left(\frac{\|y_t - y_0\| - 0.016}{0.032},\; \frac{\bar{z}_{\text{imp}} - 0.30}{0.45},\; \frac{\bar{z}_{\text{stl}} - 0.30}{0.40},\; 0\right), 0, 1\right).$$
Light fragile glass blocks yield low impedance ($\bar{z}_{\text{imp}} \le 0.10, \bar{z}_{\text{stl}} \le 0.04$), keeping initial touch ultra-gentle, whereas heavy/high-friction blocks spike $\bar{z}_{\text{imp}} \approx 1.3\text{–}1.5$ and rapidly engage full authority. An isotropic soft-threshold velocity governor adds radial damping:
$$f_{\text{damp}}(\dot{y}) = \beta\,\dot{y} + k_{\text{gov}}\max(0, \|\dot{y}\| - v_{\text{cap}})\frac{\dot{y}}{\|\dot{y}\|}.$$

### 2.3 Three-Factor Fast-Weight Plasticity & Isotropic SVD-RLS
At each step, the virtual control torque is:
$$u_{\text{virtual}} = u_{\text{grav}} + \alpha (u_{\text{base}} - u_{\text{grav}}) + u_{\text{prior}} + W_{\text{fast}} h_t - u_{\text{damp}}, \qquad u_{\text{cmd}} = A_{\text{rls}}^\top(A_{\text{rls}} A_{\text{rls}}^\top + \lambda_A^2 I)^{-1} u_{\text{virtual}}.$$
- `A_rls` (`3×3`) tracks actuator cross-mixing/decay online via forgetting-factor RLS with SPD-preserving covariance updates and singular-value clamping $[0.38, 1.05]$.
- `W_fast` (`3×64`) updates via eligibility trace $e_t = \gamma e_{t-1} + (1 - \gamma) h_t$ and rank-one modulated outer product:
  $$W_{\text{fast}} \leftarrow \operatorname{clip}_F\!\left((1 - \lambda_w) W_{\text{fast}} + \eta_{\text{base}}\eta_{\text{scale}}\, m_{\text{post}} \otimes \frac{e_t}{\|e_t\|^2 + 1}\right),$$
  with 6 scalar gains $(\alpha_{\text{touch}}, \alpha_{\text{push}}, \beta, \eta_{\text{scale}}, \text{rls}_{\text{scale}}, v_{\text{cap,touch}})$ produced by the 351-parameter `Phase3GrandSlamModulator` trained via pure physical-outcome antithetic ES on seed `9100` (uniform random visuals on all 18 worlds; `load` & `compound` excluded).

### 2.4 Zero-Cache State-Dependent Parametric Wake-Sleep + REM Dreams
- `CorticalFamiliarityAE`: Autoencoder on unit visual vectors $v \in S^{15}$, trained with Voronoi off-manifold attraction so unseen OOF visuals produce high reconstruction error (`rerr_min = 0.7081` vs `0.28` threshold → `0/120` false triggers).
- `CorticalStateAdapter(v, h_t)`: Parametric MLP mapping `(v, h_t) -> (Δu_slow [3], ΔA [3×3], caut)` that conjugates cleanly under $(R_{\text{prop}}, R_{\text{act}}, R_{\text{task}})$ via `head_du -> R_act @ head_du` and `head_dA -> kron(R_act, R_act) @ head_dA`.
- **Parametric REM Pseudo-Rehearsal**: Before overwriting weights in Sleep $k \ge 2$, the agent iterates the frozen previous `old_ae` 6 steps from 2048 isotropic Gaussian visual seeds to rediscover old attractor prototypes, samples synthetic hidden states $H_d \sim \mathcal{N}(h_{\text{mean}}, \operatorname{diag}(h_{\text{std}}^2))$, distills `(V_dc, H_d) -> (DU_d, dA_dc, caut)` jointly with the new Wake batch, and executes `self._wake_hipp_buf.clear()` (`buf == 0` guaranteed after every Sleep).

---

## 3. Cross-Prototype Evolution (5 Held-Out Seeds `8100..8104`)

| Prototype | Core Lines | OOF-120 | Unseen Frag Crush↓ | Disguise `E→D` | Tight-H Gain (vs NoDr) | Std `H=90` (vs InEp) | FamFrag PeakCF | `P3A` ConjDrift | WakeBuf | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Proto 5** (Waypoint RLS) | 487 | 60.8% | 77.5% | 82.5% | — | — | — | 0.000 pp | 0 | 0.203 |
| **Proto 6** (Endog. Meta, HeldOutOOF) | 586 | **81.7%** | 37.5% | **92.5%** | — | — | — | 0.000 pp | 0 | 0.593 |
| **Proto 7** (Zero-Cache Wake-Sleep) | 485 | 62.5% | 45.0% | 72.5% | +33.0 pp (+23.5 pp) | 62.5% (-7.0 pp) | 3.86 N | 0.000 pp | 0 | 0.600 |
| **Proto 8** (GravComp + IsoAdam) | 491 | 47.5% | 5.0% | 67.5% | +25.0 pp (+20.5 pp) | 48.5% (-9.5 pp) | 2.61 N | 0.000 pp | 0 | 0.630 |
| **Proto 9** (Impedance + StateWS) | **495** | **80.0%** | **2.5%** | 70.0% | **+53.0 pp (+38.5 pp)** | **91.5% (+2.5 pp)** | **1.77 N** (`-41.8%`) | **0.000 pp**\* | **0** | **0.668** |
