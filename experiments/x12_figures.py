# experiments/x12_figures.py
"""X12 실데이터(UNSW-NB15) 성과 그림 생성. 논문용.
  figA: DELTA 가중치 다이내믹스 (C_conn -> A_volume 크로스오버, 실데이터)
  figB: 누적 오답 (DELTA vs 붕괴 baseline)
  figC: 구조적 엔트로피 궤적
  figD: 구간별 정확도 막대 (Phase1 정상 / Phase2 위험, 10 seeds 평균)
저장: saved_plots/x12_real/
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from x12_unsw import (load, build_stream, run_on_stream, AGENT_NAMES)
from models.delta_core import DeltaAggregator
from models.baselines import (SimpleCumulativeAggregator, FixedLRAggregator,
    HedgeAggregator, DiscountedTrustAggregator, BayesianAggregator, ChangePointResetAggregator)

plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
OUT = os.path.join(config.PROJECT_ROOT, "saved_plots", "x12_real")
os.makedirs(OUT, exist_ok=True)

R1, R2, T = "Exploits", "Generic", 1600


def main():
    df = load()
    # 대표 시드 1개로 궤적 그림
    preds, labels, shift, accs = build_stream(df, R1, R2, T, seed=0)
    print("agent P1/P2 acc:", {k: (round(v[0]*100, 1), round(v[1]*100, 1)) for k, v in accs.items()})

    models = {
        "DELTA (Proposed)":  lambda: DeltaAggregator(),
        "Simple Cumulative": lambda: SimpleCumulativeAggregator(),
        "Discounted Trust":  lambda: DiscountedTrustAggregator(0.98),
        "Fixed LR-High":     lambda: FixedLRAggregator(0.50),
    }
    runs = {name: run_on_stream(mk, preds, labels) for name, mk in models.items()}
    steps = np.arange(len(labels))

    # ---- figA: DELTA 가중치 다이내믹스 ----
    delta = runs["DELTA (Proposed)"]
    W = np.stack(delta["weights"].values)
    colors = ['#d62728', '#7f7f7f', '#1f77b4', '#2ca02c']  # A red, B gray, C blue, D green
    plt.figure(figsize=(7.2, 4))
    for j, name in enumerate(AGENT_NAMES):
        lw = 2.4 if name in ("A_volume", "C_conn") else 1.4
        plt.plot(steps, W[:, j], color=colors[j], linewidth=lw, label=name)
    plt.axvline(shift, color='black', linestyle='--', alpha=0.8, label='Zero-day shift (Exploits→Generic)')
    plt.title("DELTA Trust Weights on Real UNSW-NB15 (single-survivor zero-day)", fontsize=11, fontweight='bold')
    plt.xlabel("Stream step"); plt.ylabel("Trust weight $w_i$"); plt.ylim(0, 1.02)
    plt.legend(loc='center right', fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/figA_delta_weight_dynamics.png", dpi=300); plt.close()

    # ---- figB: 누적 오답 ----
    plt.figure(figsize=(7.2, 4))
    styles = {"DELTA (Proposed)": ('crimson', '-', 2.4), "Simple Cumulative": ('black', ':', 1.8),
              "Discounted Trust": ('darkorange', '-.', 1.8), "Fixed LR-High": ('steelblue', '--', 1.6)}
    for name, dfm in runs.items():
        cum = (1 - dfm["correct"].values).cumsum()
        c, ls, lw = styles[name]
        plt.plot(steps, cum, color=c, linestyle=ls, linewidth=lw, label=name)
    plt.axvline(shift, color='purple', linestyle='--', alpha=0.6)
    plt.title("Cumulative Errors on Real Data: Baseline Collapse vs DELTA Recovery", fontsize=11, fontweight='bold')
    plt.xlabel("Stream step"); plt.ylabel("Cumulative misclassifications")
    plt.legend(loc='upper left', fontsize=9)
    plt.tight_layout(); plt.savefig(f"{OUT}/figB_cumulative_errors.png", dpi=300); plt.close()

    # ---- figC: 엔트로피 ----
    plt.figure(figsize=(7.2, 4))
    for name, dfm in runs.items():
        c, ls, lw = styles[name]
        plt.plot(steps, dfm["entropy"].values, color=c, linestyle=ls, linewidth=lw, label=name)
    plt.axvline(shift, color='purple', linestyle='--', alpha=0.6)
    plt.title("Structural Entropy on Real Data", fontsize=11, fontweight='bold')
    plt.xlabel("Stream step"); plt.ylabel("Normalized entropy $H_{norm}$"); plt.ylim(-0.02, 1.02)
    plt.legend(loc='lower left', fontsize=9)
    plt.tight_layout(); plt.savefig(f"{OUT}/figC_entropy.png", dpi=300); plt.close()

    # ---- figD: 구간별 정확도 막대 (10 seeds 평균) ----
    bar_models = {
        "DELTA": lambda: DeltaAggregator(),
        "Fixed-Share\nHedge": lambda: HedgeAggregator(eta=1.0, share=0.1),
        "Change-Point": lambda: ChangePointResetAggregator(),
        "Bayesian": lambda: BayesianAggregator(),
        "Discounted": lambda: DiscountedTrustAggregator(0.98),
        "Simple\nCumulative": lambda: SimpleCumulativeAggregator(),
    }
    seeds = list(range(10))
    p1 = {m: [] for m in bar_models}; p2 = {m: [] for m in bar_models}
    for s in seeds:
        pr, lb, sh, _ = build_stream(df, R1, R2, T, s)
        for m, mk in bar_models.items():
            dfm = run_on_stream(mk, pr, lb)
            c = dfm["correct"].values
            p1[m].append(c[:sh].mean() * 100); p2[m].append(c[sh:].mean() * 100)
    names = list(bar_models.keys())
    p1m = [np.mean(p1[m]) for m in names]; p2m = [np.mean(p2[m]) for m in names]
    p1e = [np.std(p1[m], ddof=1) for m in names]; p2e = [np.std(p2[m], ddof=1) for m in names]
    x = np.arange(len(names)); w = 0.38
    plt.figure(figsize=(8.5, 4.2))
    plt.bar(x - w/2, p1m, w, yerr=p1e, capsize=3, label='Phase 1 (normal)', color='#8ecae6', edgecolor='black')
    plt.bar(x + w/2, p2m, w, yerr=p2e, capsize=3, label='Phase 2 (zero-day, single survivor)', color='#fb8500', edgecolor='black')
    plt.axhline(50, color='red', linestyle=':', alpha=0.6, label='chance (50%)')
    plt.xticks(x, names, fontsize=9); plt.ylabel("Accuracy (%)"); plt.ylim(0, 105)
    for i, v in enumerate(p2m):
        plt.text(i + w/2, v + 2, f"{v:.0f}", ha='center', fontsize=8, fontweight='bold')
    plt.title("Regime-Specific Accuracy on Real UNSW-NB15 (10 seeds)", fontsize=11, fontweight='bold')
    plt.legend(loc='lower left', fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/figD_regime_accuracy.png", dpi=300); plt.close()

    print(f"saved 4 figures to {OUT}")


if __name__ == "__main__":
    main()
