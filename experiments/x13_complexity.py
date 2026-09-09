# experiments/x13_complexity.py
"""
X13: DELTA의 계산 복잡도·메모리·통신비용 분석. [R1.4]

이론:
  스텝당 연산 = 보상계산 O(N) + 잠재력 갱신 O(N) + Fixed-Share softmax O(N)
             + 엔트로피 O(N) + 리더 argmax O(N) + 오류윈도우 O(1)  =>  O(N)
  메모리      = 가중치/잠재력 O(N) + 오류 윈도우 O(W), W=상수(=15)  =>  O(N)
  통신        = 에이전트 예측 수집 N개(각 1비트/스칼라)/스텝. DELTA의 엔트로피·리더오류·
                Fixed-Share는 모두 수집된 예측·가중치로 aggregator에서 국소 계산 => 추가 통신 0.
                즉 단순 가중 투표와 동일한 O(N) 통신, 오버헤드 없음.

실측: update_weights() 1회 호출 시간을 N을 늘려가며 측정 → 선형 O(N) 확인 및 baseline 대비 오버헤드.
실행: python experiments/x13_complexity.py
"""
import os
import sys
import time
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def make_models():
    from models.delta_core import DeltaAggregator
    from models.baselines import (SimpleCumulativeAggregator, HedgeAggregator,
        BayesianAggregator, ChangePointResetAggregator)
    return {
        "DELTA":            lambda: DeltaAggregator(),
        "Simple Cumulative":lambda: SimpleCumulativeAggregator(),
        "Hedge/MW":         lambda: HedgeAggregator(eta=1.0),
        "Bayesian BMA":     lambda: BayesianAggregator(),
        "Change-Point":     lambda: ChangePointResetAggregator(),
    }


def time_update(make_agg, N, n_calls=4000, seed=0):
    rng = np.random.RandomState(seed)
    config.NUM_AGENTS = N
    agg = make_agg()
    preds = rng.randint(0, 2, size=(n_calls, N)).tolist()
    labels = rng.randint(0, 2, size=n_calls)
    # warmup
    for i in range(200):
        agg.update_weights(preds[i], int(labels[i]))
    t0 = time.perf_counter()
    for i in range(n_calls):
        agg.update_weights(preds[i], int(labels[i]))
    dt = (time.perf_counter() - t0) / n_calls * 1e6  # microseconds/call
    return dt


def main():
    Ns = [2, 4, 8, 16, 32, 64, 128, 256]
    models = make_models()

    print("=" * 90)
    print("X13  스텝당 update_weights() 시간 (microseconds/call), N 스케일링")
    print("=" * 90)
    header = f"{'N':>6}" + "".join(f"{m:>18}" for m in models)
    print(header); print("-" * len(header))
    table = {m: [] for m in models}
    for N in Ns:
        row = []
        for m, mk in models.items():
            dt = time_update(mk, N)
            table[m].append(dt); row.append(dt)
        print(f"{N:>6}" + "".join(f"{v:>18.3f}" for v in row))

    print("\n선형성 확인 (time ≈ a + b·N, 최소제곱 적합):")
    for m in models:
        b, a = np.polyfit(Ns, table[m], 1)
        # R^2
        pred = a + b * np.array(Ns)
        ss_res = np.sum((np.array(table[m]) - pred) ** 2)
        ss_tot = np.sum((np.array(table[m]) - np.mean(table[m])) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
        print(f"  {m:<18} b={b:.4f} us/agent,  a={a:.3f} us,  R^2={r2:.4f}")

    # DELTA 오버헤드
    over = np.array(table["DELTA"]) / np.array(table["Simple Cumulative"])
    print(f"\nDELTA / Simple-Cumulative 시간 비율: min={over.min():.2f}x, max={over.max():.2f}x, mean={over.mean():.2f}x")

    # 그림
    try:
        import matplotlib.pyplot as plt
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        out = os.path.join(config.PROJECT_ROOT, "saved_plots", "x13")
        os.makedirs(out, exist_ok=True)
        plt.figure(figsize=(7, 4.2))
        for m in models:
            plt.plot(Ns, table[m], marker='o', linewidth=2, label=m)
        plt.xlabel("Number of agents N"); plt.ylabel("Time per update (μs)")
        plt.title("Per-Step Computational Cost vs N (linear O(N))", fontsize=11, fontweight='bold')
        plt.legend(fontsize=8); plt.tight_layout()
        plt.savefig(f"{out}/x13_time_vs_N.png", dpi=300); plt.close()
        print(f"\nsaved figure to {out}/x13_time_vs_N.png")
    except Exception as e:
        print("plot skipped:", e)

    print("\n" + "=" * 90)
    print("복잡도 요약 (스텝당)")
    print("=" * 90)
    print(f"{'Model':<20}{'Time':>10}{'Memory':>10}{'Comm':>10}   비고")
    print("-" * 70)
    print(f"{'DELTA':<20}{'O(N)':>10}{'O(N)':>10}{'O(N)':>10}   +리더오류 윈도우 O(W), W=상수; 통신 오버헤드 0")
    print(f"{'Simple Cumulative':<20}{'O(N)':>10}{'O(N)':>10}{'O(N)':>10}")
    print(f"{'Hedge/MW, Bayesian':<20}{'O(N)':>10}{'O(N)':>10}{'O(N)':>10}")
    print(f"{'Change-Point':<20}{'O(N)':>10}{'O(N+W)':>10}{'O(N)':>10}   윈도우 버퍼")
    print("\n=> 모든 신뢰집계 기법이 스텝당 O(N). DELTA는 상수배 오버헤드만 추가하며 통신비용 증가 없음.")


if __name__ == "__main__":
    main()
