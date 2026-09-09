# utils/harness.py
"""
확장 실험용 통계 하네스 (Phase B).

- 임의의 aggregator를 MultiAgentEnv(확장 환경) 위에서 M개 시드로 반복 실행
- 지표(Acc P1/P2, L_trans, I_stat, meanH) 계산
- 평균 ± 95% CI, DELTA 대비 paired Wilcoxon 검정
- 지연/결측 피드백(E4/E5) 지원: 예측을 버퍼링해 라벨과 올바르게 페어링

aggregator 공통 인터페이스: update_weights(predictions, true_label) -> (weights, alpha, entropy)
make_aggregator: 새 aggregator를 반환하는 callable (config.NUM_AGENTS 세팅 후 호출됨)
"""
import os
import sys
from collections import deque, defaultdict

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from environment.scenario_gen import MultiAgentEnv, EnvConfig
from models.baselines import normalized_entropy


def shift_points(cfg):
    """regime 시작점 중 0보다 큰 것 = shift 시점 목록."""
    pts = [s for (s, _) in cfg.regimes if s > 0]
    return pts if pts else [cfg.total_steps // 2]


def run_model_on_env(make_aggregator, cfg, seed, delay=0, missing=0.0):
    """단일 모델을 확장 환경에서 1회 실행하고 스텝별 상태 DataFrame 반환.
    delay/missing 이 있으면 예측을 버퍼링해 라벨과 페어링(도착 시점에 업데이트)."""
    old_n, old_t = config.NUM_AGENTS, config.TOTAL_STEPS
    config.NUM_AGENTS = cfg.n_agents
    config.TOTAL_STEPS = cfg.total_steps
    try:
        np.random.seed(seed)
        env = MultiAgentEnv(cfg=cfg)
        agg = make_aggregator()
        rows = []
        cum_err = 0
        pending = deque()  # (arrival_step, preds, y)
        for t in range(cfg.total_steps):
            step = env.step()
            preds = step["predictions"]
            y = step["true_label"]

            # 현재(업데이트 이전) 가중치로 운영 의사결정
            w = np.asarray(agg.weights, dtype=float)
            sig = float(np.sum(w * np.asarray(preds, dtype=float)))
            sys_pred = 1 if sig >= 0.5 else 0
            correct = int(sys_pred == y)
            cum_err += (0 if correct else 1)
            rows.append({"step": t, "weights": w, "correct": correct,
                         "cumulative_error": cum_err, "entropy": normalized_entropy(w),
                         "regime_id": step["regime_id"]})

            # 피드백 스케줄링 (E5: 확률적으로 라벨 유실)
            if missing <= 0 or np.random.random() >= missing:
                pending.append((t + delay, list(preds), y))
            # 도착한 피드백으로 업데이트 (E4: 지연)
            while pending and pending[0][0] <= t:
                _, bp, by = pending.popleft()
                agg.update_weights(bp, by)

        return pd.DataFrame(rows)
    finally:
        config.NUM_AGENTS = old_n
        config.TOTAL_STEPS = old_t


def measure_metrics(df, cfg):
    """DataFrame → 지표 dict. L_trans는 각 shift별로 측정(평균/최악 포함)."""
    shifts = shift_points(cfg)
    first = shifts[0]
    W = np.stack(df["weights"].values)          # (T, N)
    correct = df["correct"].values

    acc_p1 = correct[:first].mean() * 100.0
    acc_p2 = correct[first:].mean() * 100.0

    # 각 shift에서: 직전 지배 에이전트를 다른 에이전트가 추월하기까지의 스텝 수
    ltrans = []
    for sh in shifts:
        lo = max(0, sh - 50)
        dom = int(np.argmax(W[lo:sh].mean(axis=0)))
        L = np.nan
        for dt in range(0, cfg.total_steps - sh):
            row = W[sh + dt]
            j = int(np.argmax(row))
            if j != dom and row[j] > row[dom]:
                L = dt
                break
        ltrans.append(L)
    ltrans = np.array(ltrans, dtype=float)

    # I_stat: 첫 shift 이전 구간 지배 에이전트 가중치 변동성
    dom0 = int(np.argmax(W[:first].mean(axis=0)))
    dom_w = W[:first, dom0]
    i_raw = float(np.std(dom_w))                                  # 논문 Eq.16 정의(원 std)
    ma = pd.Series(dom_w).rolling(25, min_periods=1, center=True).mean().values
    i_det = float(np.std(dom_w - ma))                            # 추세 제거 변동성

    return {
        "acc_P1": acc_p1,
        "acc_P2": acc_p2,
        "L_trans": float(np.nanmean(ltrans)),
        "L_trans_worst": float(np.nanmax(ltrans)) if not np.all(np.isnan(ltrans)) else np.nan,
        "I_stat_raw": i_raw,
        "I_stat_detrended": i_det,
        "meanH": float(df["entropy"].mean()),
    }


def evaluate(make_aggregator, cfg, seeds, delay=0, missing=0.0):
    """여러 시드에 대해 지표를 수집. 반환: {metric: np.array(seeds)}"""
    acc = defaultdict(list)
    for s in seeds:
        df = run_model_on_env(make_aggregator, cfg, s, delay=delay, missing=missing)
        for k, v in measure_metrics(df, cfg).items():
            acc[k].append(v)
    return {k: np.array(v, dtype=float) for k, v in acc.items()}


def summarize(arr):
    """평균과 95% CI 반폭. NaN은 제외."""
    a = np.asarray(arr, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return np.nan, np.nan
    m = a.mean()
    ci = 1.96 * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
    return m, ci


def wilcoxon_vs(a, b):
    """paired Wilcoxon signed-rank p-value (a vs b). NaN 쌍 제외."""
    from scipy.stats import wilcoxon
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) < 1 or np.all(a == b):
        return float("nan")
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return float("nan")


def compare(models, cfg, seeds, ref="DELTA (Proposed)",
            metric_keys=("acc_P1", "acc_P2", "L_trans", "I_stat_detrended", "meanH"),
            delay=0, missing=0.0, verbose=True):
    """여러 모델을 동일 조건에서 평가하고 표를 출력. ref 대비 Wilcoxon p값 포함.
    반환: {model: {metric: np.array}}"""
    results = {name: evaluate(mk, cfg, seeds, delay=delay, missing=missing)
               for name, mk in models.items()}
    if verbose:
        header = f"{'Model':<26}" + "".join(f"{k:>20}" for k in metric_keys)
        print(header)
        print("-" * len(header))
        for name, res in results.items():
            cells = []
            for k in metric_keys:
                m, ci = summarize(res[k])
                cells.append(f"{m:>8.2f}±{ci:<5.2f}")
            line = f"{name:<26}" + "".join(f"{c:>20}" for c in cells)
            print(line)
        # ref 대비 유의성 (L_trans, acc_P2)
        if ref in results:
            print(f"\n[Wilcoxon p-value vs {ref}] (acc_P2 / L_trans)")
            for name, res in results.items():
                if name == ref:
                    continue
                p_acc = wilcoxon_vs(results[ref]["acc_P2"], res["acc_P2"])
                p_lat = wilcoxon_vs(results[ref]["L_trans"], res["L_trans"])
                print(f"  {name:<26} acc_P2 p={p_acc:.4g} | L_trans p={p_lat:.4g}")
    return results
