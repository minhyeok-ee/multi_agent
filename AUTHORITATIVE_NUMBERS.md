# Authoritative manuscript numbers (synthetic canonical, N=4, 50 seeds, 95% CI)

Source: utils/harness.evaluate on EnvConfig(n_agents=4, total_steps=1000), seeds 0-49. Reproducible.
I_stat = detrended volatility (std of dominant weight around 25-step moving mean, isolating volatility from the one-time concentration transient).

| Model | Acc P1 | Acc P2 | L_trans | I_stat | meanH |
|---|---|---|---|---|---|
| Simple Cumulative     | 89.9±0.3 | 50.3±0.7 | 221.5±4.8 | 0.005 | 0.99 |
| Fixed LR-Low (0.01)   | 93.3±0.3 | 54.3±0.9 | 221.5±4.8 | 0.002 | 0.61 |
| Fixed LR-High (0.50)  | 87.3±0.4 | 84.6±0.6 |  1.6±0.3  | 0.084 | 0.49 |
| Hedge/MW              | 94.9±0.3 | 54.5±0.9 | 220.3±4.8 | 0.035 | 0.01 |
| Fixed-Share Hedge     | 94.4±0.3 | 88.7±0.3 |  2.9±0.3  | 0.083 | 0.61 |
| Discounted Trust      | 89.9±0.3 | 67.2±0.5 | 19.2±0.8  | 0.004 | 0.93 |
| Bayesian BMA          | 94.9±0.3 | 54.5±0.9 | 220.9±4.8 | 0.042 | 0.01 |
| Change-Point Reset    | 94.5±0.3 | 87.5±0.3 |  7.8±1.4  | 0.015 | 0.13 |
| **DELTA (Proposed)**  | 94.7±0.3 | 87.0±0.6 | 12.0±1.1  | 0.009 | 0.43 |

Honest claims: DELTA recovers (P2 87.0%) where Simple Cumulative/LR-Low/Hedge/MW/Bayesian collapse (~50-55%); L_trans 12.0 comparable to agile methods; I_stat 0.009 = ~9x calmer than LR-High/Fixed-Share Hedge (0.084/0.083), near LR-Low's calmness (0.002) but ~18x faster. NOT the single best on P2-acc (Fixed-Share Hedge 88.7) or speed (LR-High 1.6) — DELTA wins on the stability-agility BALANCE.

Real data (UNSW-NB15, Exploits→Generic, 30 seeds): DELTA P1 82.3 / P2 79.0, I_stat 0.03; Simple Cumulative P2 40.2, Discounted P2 39.8 (collapse below chance); Fixed LR-High 79.4, Change-Point 78.6, Fixed-Share Hedge 73.3, Bayesian 73.1. View accuracies P1/P2: A_volume 75.5/81.8, B_timing 67.0/40.4, C_conn 81.9/41.1, D_content 59.9/39.8 (C_conn is the collapsing leader, A_volume the sole survivor). Redundant scenario DoS→Generic: no baseline collapses.
Complexity (X13): O(N) time/mem/comm, 14.7μs@N=2→96.7μs@N=256, 2.3x vs Simple Cumulative.

Scalability (X1, 50 seeds): N=2 P2 87.7/L 13.1/I 0.009; N=4 87.0/12.0/0.009; N=8 85.1/13.0/0.010; N=16 82.3/12.4/0.010; N=32 80.9/12.4/0.009.
Ablation (X10, 50 seeds): A0 full 87.0/12.0/0.009/H0.43; A1 static 54.2/221/–/H0.72; A2 no-floor 87.4/9.8/0.01/H0.17; A3 error-only 87.1/17.6/0.01/H0.40; A3 entropy-only 86.1/1.6/0.06/H0.56 (P1 90.8).
