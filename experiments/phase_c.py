# experiments/phase_c.py
"""
Phase C: 확장 실험 매트릭스 X1–X11 실행.
목적: (1) 각 리뷰어 코멘트에 답하는 증거 생성, (2) 확장축이 하이브리드 컨트롤러를
깨뜨리는 지점(특히 지연/결측/Byzantine) 식별.

실행: python experiments/phase_c.py            (전체)
      python experiments/phase_c.py x4 x6      (일부만)
결과 요약은 콘솔에, 상세 CSV는 results/phase_c/ 에 저장.
"""
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from environment.scenario_gen import EnvConfig
from models.delta_core import DeltaAggregator
from models.baselines import (SimpleCumulativeAggregator, FixedLRAggregator,
    HedgeAggregator, DiscountedTrustAggregator, BayesianAggregator, ChangePointResetAggregator)
from utils.harness import evaluate, summarize, compare, wilcoxon_vs

SEEDS = list(range(50))
OUT = os.path.join(config.PROJECT_ROOT, "results", "phase_c")
os.makedirs(OUT, exist_ok=True)

# 강건성 실험용 대표 모델 (DELTA + 신호 ablation + 강한 비-DELTA 비교군)
def robust_models():
    return {
        "DELTA (hybrid)":     lambda: DeltaAggregator(),
        "DELTA error-only":   lambda: DeltaAggregator(controller="error"),
        "Fixed-Share Hedge":  lambda: HedgeAggregator(eta=1.0, share=0.1),
        "Change-Point Reset": lambda: ChangePointResetAggregator(),
    }

def fmt(res, key):
    m, ci = summarize(res[key]); return f"{m:6.1f}±{ci:4.1f}"

def sweep_table(title, param_name, param_values, make_cfg, models, keys=("acc_P2", "L_trans", "I_stat_detrended"),
                run_kwargs_fn=None):
    print(f"\n{'='*100}\n{title}\n{'='*100}")
    rows = []
    for mname, mk in models.items():
        cells = []
        for pv in param_values:
            cfg = make_cfg(pv)
            rk = run_kwargs_fn(pv) if run_kwargs_fn else {}
            res = evaluate(mk, cfg, SEEDS, **rk)
            cell = " / ".join(fmt(res, k) for k in keys)
            cells.append(cell)
            for k in keys:
                m, ci = summarize(res[k])
                rows.append({"param": pv, "model": mname, "metric": k, "mean": m, "ci": ci})
        print(f"  {mname:<20}")
        for pv, c in zip(param_values, cells):
            print(f"      {param_name}={pv:<8}:  {c}")
    print(f"  (셀 = {' / '.join(keys)})")
    return pd.DataFrame(rows)


# ---------- X1: 규모 N (+ runtime) ----------  R1.2, R3.2, R1.4
def x1_scale():
    print(f"\n{'='*100}\nX1  규모 N 확장 (+ 스텝당 실행시간)  [R1.2, R3.2, R1.4]\n{'='*100}")
    models = {"DELTA (hybrid)": lambda: DeltaAggregator(),
              "Fixed-Share Hedge": lambda: HedgeAggregator(eta=1.0, share=0.1)}
    rows = []
    for N in [2, 4, 8, 16, 32]:
        for mname, mk in models.items():
            cfg = EnvConfig(n_agents=N, total_steps=1000)
            t0 = time.perf_counter()
            res = evaluate(mk, cfg, SEEDS)
            dt = (time.perf_counter() - t0) / (len(SEEDS) * 1000) * 1e3  # ms/step
            a2, _ = summarize(res["acc_P2"]); L, _ = summarize(res["L_trans"]); I, _ = summarize(res["I_stat_detrended"])
            print(f"  N={N:<3} {mname:<20} acc_P2={a2:5.1f}  L_trans={L:6.1f}  I_stat={I:.3f}  {dt:.3f} ms/step")
            rows.append({"N": N, "model": mname, "acc_P2": a2, "L_trans": L, "I_stat": I, "ms_per_step": dt})
    return pd.DataFrame(rows)


# ---------- X2: 반복/다중 shift ----------  R3.2, R3.6
def x2_recurring():
    def make_cfg(_):
        # 250마다 지배 에이전트 교대 (0↔1)
        regs = [(0,   [0.95, 0.10, 0.55, 0.65]),
                (250, [0.10, 0.90, 0.55, 0.40]),
                (500, [0.90, 0.10, 0.55, 0.65]),
                (750, [0.10, 0.90, 0.55, 0.40])]
        return EnvConfig(n_agents=4, total_steps=1000, regimes=regs)
    print(f"\n{'='*100}\nX2  반복/다중 shift (250스텝마다 교대)  [R3.2, R3.6]\n{'='*100}")
    for mname, mk in robust_models().items():
        res = evaluate(mk, make_cfg(None), SEEDS)
        Lm, Lc = summarize(res["L_trans"]); Lw, _ = summarize(res["L_trans_worst"]); a2, _ = summarize(res["acc_P2"])
        print(f"  {mname:<20} mean L_trans/shift={Lm:5.1f}±{Lc:.1f}  worst={Lw:5.1f}  acc(post1)={a2:5.1f}")


# ---------- X3: 점진적 drift ----------  R3.2
def x3_drift():
    def make_cfg(d): return EnvConfig(n_agents=4, total_steps=1000, drift_steps=d)
    return sweep_table("X3  급변 vs 점진적 drift (drift_steps)  [R3.2]",
                       "drift", [0, 50, 200], make_cfg, robust_models(),
                       keys=("acc_P2", "L_trans"))


# ---------- X4: 지연 피드백 ----------  R3.6, R3.5  (컨트롤러 파손 예상)
def x4_delay():
    def make_cfg(_): return EnvConfig(n_agents=4, total_steps=1000)
    return sweep_table("X4  지연 피드백 (라벨이 d 스텝 늦게 도착)  [R3.6, R3.5]  ** 파손 예상 **",
                       "delay", [0, 5, 20, 50], make_cfg, robust_models(),
                       keys=("acc_P2", "L_trans"),
                       run_kwargs_fn=lambda d: {"delay": d})


# ---------- X5: 결측 라벨 ----------  R3.6  (컨트롤러 파손 예상)
def x5_missing():
    def make_cfg(_): return EnvConfig(n_agents=4, total_steps=1000)
    return sweep_table("X5  결측 라벨 (비율 rho의 스텝에 정답 없음)  [R3.6]  ** 파손 예상 **",
                       "rho", [0.0, 0.2, 0.5, 0.8], make_cfg, robust_models(),
                       keys=("acc_P2", "L_trans"),
                       run_kwargs_fn=lambda r: {"missing": r})


# ---------- X6: Byzantine ----------  R3.2, R3.5  (컨트롤러 파손 예상)
def x6_byzantine():
    # N=8, byzantine 수를 늘려가며 (invert). 구원자(agent1)는 정상 유지.
    def make_cfg(nby):
        ids = tuple(range(2, 2 + nby))  # 방해자들 중 일부를 적대적으로
        return EnvConfig(n_agents=8, total_steps=1000, byzantine_ids=ids, byzantine_mode="invert")
    return sweep_table("X6  Byzantine 에이전트 (N=8, 방해자 중 nby개가 항상 오답)  [R3.2, R3.5]  ** 파손 예상 **",
                       "nby", [0, 1, 3, 5], make_cfg, robust_models(),
                       keys=("acc_P2", "L_trans"))

# ---------- X6b: Byzantine이 '리더'를 교란 ----------
def x6b_byzantine_leader():
    # 구원자(agent1)를 Byzantine으로 만들어 리더-오류 신호 교란 시도
    def make_cfg(_):
        return EnvConfig(n_agents=4, total_steps=1000, byzantine_ids=(1,), byzantine_mode="invert")
    print(f"\n{'='*100}\nX6b  Byzantine이 구원자(agent1)를 장악한 경우  [R3.5]\n{'='*100}")
    for mname, mk in robust_models().items():
        res = evaluate(mk, make_cfg(None), SEEDS)
        a2, _ = summarize(res["acc_P2"]); L, _ = summarize(res["L_trans"])
        print(f"  {mname:<20} acc_P2={a2:5.1f}  L_trans={L:6.1f}  (구원자가 오염됨→회복 불가 예상)")


# ---------- X7: 상관 에이전트 ----------  R3.2
def x7_correlation():
    def make_cfg(rho): return EnvConfig(n_agents=4, total_steps=1000, correlation=rho)
    return sweep_table("X7  상관 에이전트 (correlation)  [R3.2]",
                       "corr", [0.0, 0.3, 0.6, 0.9], make_cfg, robust_models(),
                       keys=("acc_P1", "acc_P2", "L_trans"))


# ---------- X8: 통신 실패(dropout) ----------  R3.2
def x8_dropout():
    def make_cfg(p): return EnvConfig(n_agents=4, total_steps=1000, dropout_prob=p)
    return sweep_table("X8  통신 실패 / dropout  [R3.2]",
                       "drop", [0.0, 0.1, 0.3, 0.5], make_cfg, robust_models(),
                       keys=("acc_P2", "L_trans"))


# ---------- X9: 확장 baseline 종합 비교 ----------  R1.3, R3.6
def x9_baselines():
    print(f"\n{'='*100}\nX9  확장 baseline 종합 비교 (정규 N=4)  [R1.3, R3.6]\n{'='*100}")
    models = {
        "DELTA (Proposed)":  lambda: DeltaAggregator(),
        "Fixed-Share Hedge": lambda: HedgeAggregator(eta=1.0, share=0.1),
        "Hedge/MW":          lambda: HedgeAggregator(eta=1.0),
        "Discounted Trust":  lambda: DiscountedTrustAggregator(0.98),
        "Bayesian BMA":      lambda: BayesianAggregator(),
        "Change-Point Reset":lambda: ChangePointResetAggregator(),
        "Simple Cumulative": lambda: SimpleCumulativeAggregator(),
        "Fixed LR-Low":      lambda: FixedLRAggregator(0.01),
        "Fixed LR-High":     lambda: FixedLRAggregator(0.50),
    }
    compare(models, EnvConfig(n_agents=4, total_steps=1000), SEEDS)


# ---------- X10: Ablation ----------  R3.6
def x10_ablation():
    print(f"\n{'='*100}\nX10  Ablation (두 컴포넌트 + 컨트롤러 신호)  [R3.6]\n{'='*100}")
    models = {
        "A0 Full DELTA":        lambda: DeltaAggregator(),
        "A1 static LR":         lambda: DeltaAggregator(controller="static"),
        "A2 no fixed-share":    lambda: DeltaAggregator(fixed_share=False),
        "A3 error-only":        lambda: DeltaAggregator(controller="error"),
        "A3 entropy-only":      lambda: DeltaAggregator(controller="entropy"),
    }
    compare(models, EnvConfig(n_agents=4, total_steps=1000), SEEDS,
            metric_keys=("acc_P1", "acc_P2", "L_trans", "I_stat_detrended", "meanH"))


# ---------- X11: 하이퍼파라미터 민감도 (튜닝/평가 분리) ----------  R1.3, R3.6
def x11_sensitivity():
    print(f"\n{'='*100}\nX11  하이퍼파라미터 민감도 (평가 시드 = 100~111, 튜닝과 분리)  [R1.3, R3.6]\n{'='*100}")
    eval_seeds = list(range(100, 112))
    cfg = EnvConfig(n_agents=4, total_steps=1000)
    base = dict(GAMMA=config.GAMMA, TRIGGER_THRESHOLD=config.TRIGGER_THRESHOLD,
                COLLAPSE_GAIN=config.COLLAPSE_GAIN, S_CURVE_STEEPNESS=config.S_CURVE_STEEPNESS,
                ERROR_WINDOW=config.ERROR_WINDOW, MAX_LEARNING_RATE=config.MAX_LEARNING_RATE)
    grid = {
        "GAMMA":            [0.05, 0.10, 0.15, 0.25],
        "TRIGGER_THRESHOLD":[0.15, 0.30, 0.45],
        "COLLAPSE_GAIN":    [0.0, 1.0, 2.0],
        "S_CURVE_STEEPNESS":[5, 10, 20],
        "ERROR_WINDOW":     [5, 15, 30],
        "MAX_LEARNING_RATE":[0.3, 0.5, 0.8],
    }
    for pname, pvals in grid.items():
        print(f"  [{pname}]")
        for pv in pvals:
            setattr(config, pname, pv)
            res = evaluate(lambda: DeltaAggregator(), cfg, eval_seeds)
            a2, _ = summarize(res["acc_P2"]); L, _ = summarize(res["L_trans"]); I, _ = summarize(res["I_stat_detrended"])
            print(f"      {pname}={pv:<6}: acc_P2={a2:5.1f}  L_trans={L:6.1f}  I_stat={I:.3f}")
            setattr(config, pname, base[pname])  # 복원


ALL = {
    "x1": x1_scale, "x2": x2_recurring, "x3": x3_drift, "x4": x4_delay,
    "x5": x5_missing, "x6": x6_byzantine, "x6b": x6b_byzantine_leader,
    "x7": x7_correlation, "x8": x8_dropout, "x9": x9_baselines,
    "x10": x10_ablation, "x11": x11_sensitivity,
}

if __name__ == "__main__":
    which = sys.argv[1:] or list(ALL.keys())
    for name in which:
        ALL[name]()
