# experiments/x12_unsw.py
"""
X12: 실 IDS 데이터(UNSW-NB15)에서 DELTA 평가. [R1.2, R3.6]

에이전트 = feature view별 탐지기(LogisticRegression). regime shift = 공격군 전환
(benign+DoS → benign+Generic). regime-1 리더(C_conn)가 새 공격군에서 붕괴하고
A_volume가 구원자로 부상하는 inverse-failure가 실데이터에서 emergent하게 발생한다.

에이전트 신뢰도 프로파일이 손으로 설정된 것이 아니라 실데이터에서 나오므로
R3.2의 'manually inverted reliability' 비판을 정면으로 해소한다.

실행: python experiments/x12_unsw.py
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
config.NUM_AGENTS = 4  # 4 view-agents

from environment.scenario_gen import EnvConfig
from models.delta_core import DeltaAggregator
from models.baselines import (SimpleCumulativeAggregator, FixedLRAggregator,
    HedgeAggregator, DiscountedTrustAggregator, BayesianAggregator, ChangePointResetAggregator,
    normalized_entropy)
from utils.harness import measure_metrics, summarize, wilcoxon_vs

BASE = r"C:\Users\jmhye\.cache\kagglehub\datasets\dhoogla\unswnb15\versions\5"
AGENT_NAMES = ["A_volume", "B_timing", "C_conn", "D_content"]
VIEWS = {
    "A_volume":  ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload", "sloss", "dloss"],
    "B_timing":  ["sinpkt", "dinpkt", "sjit", "djit", "tcprtt", "synack", "ackdat"],
    "C_conn":    ["proto_freq", "swin", "stcpb", "dtcpb", "dwin", "is_sm_ips_ports",
                  "ct_src_dport_ltm", "ct_dst_sport_ltm"],
    "D_content": ["smean", "dmean", "trans_depth", "response_body_len",
                  "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd"],
}


def load():
    tr = pd.read_parquet(os.path.join(BASE, "UNSW_NB15_training-set.parquet"))
    te = pd.read_parquet(os.path.join(BASE, "UNSW_NB15_testing-set.parquet"))
    df = pd.concat([tr, te], ignore_index=True)
    df["proto_freq"] = df["proto"].map(df["proto"].value_counts(normalize=True))
    oh = pd.get_dummies(df[["service", "state"]], prefix=["svc", "st"]).astype(float)
    df = pd.concat([df, oh], axis=1)
    VIEWS["C_conn"] = VIEWS["C_conn"] + list(oh.columns)
    return df


def vmat(df, v):
    return df[VIEWS[v]].astype(float).replace([np.inf, -np.inf], 0).fillna(0).values


def train_agents(df_train):
    agents = {}
    y = df_train["label"].values
    for v in AGENT_NAMES:
        X = vmat(df_train, v)
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(max_iter=200).fit(sc.transform(X), y)
        agents[v] = (sc, clf)
    return agents


def predict_all(agents, df):
    """각 에이전트의 이진 예측 (len(df), 4)."""
    P = np.zeros((len(df), len(AGENT_NAMES)), dtype=int)
    for j, v in enumerate(AGENT_NAMES):
        sc, clf = agents[v]
        P[:, j] = clf.predict(sc.transform(vmat(df, v)))
    return P


def build_stream(df, r1_attack, r2_attack, T_phase, seed):
    """regime-1/2 스트림과 각 스텝의 에이전트 예측·라벨 생성."""
    rng = np.random.RandomState(seed)
    benign = df[df["attack_cat"] == "Normal"]
    b_tr = benign.sample(frac=0.5, random_state=seed)
    b_ev = benign.drop(b_tr.index)

    # 학습: benign + regime1 공격
    a1 = df[df["attack_cat"] == r1_attack]
    a1_tr = a1.sample(frac=0.5, random_state=seed)
    a1_ev = a1.drop(a1_tr.index)
    train_set = pd.concat([b_tr.sample(min(8000, len(b_tr)), random_state=seed),
                           a1_tr.sample(min(8000, len(a1_tr)), random_state=seed)])
    agents = train_agents(train_set)

    a2_ev = df[df["attack_cat"] == r2_attack]

    def phase_pool(attack_ev, benign_ev, n):
        a = attack_ev.sample(min(n, len(attack_ev)), random_state=rng)
        b = benign_ev.sample(min(n, len(benign_ev)), random_state=rng)
        pool = pd.concat([a, b]).sample(frac=1.0, random_state=rng)  # shuffle
        return pool

    b_ev1 = b_ev.sample(frac=0.5, random_state=seed)
    b_ev2 = b_ev.drop(b_ev1.index)
    p1 = phase_pool(a1_ev, b_ev1, T_phase // 2)
    p2 = phase_pool(a2_ev, b_ev2, T_phase // 2)
    stream = pd.concat([p1, p2], ignore_index=True)

    preds = predict_all(agents, stream)
    labels = stream["label"].values
    shift = len(p1)
    # 참고용: phase별 에이전트 정확도
    accs = {}
    for j, v in enumerate(AGENT_NAMES):
        accs[v] = ((preds[:shift, j] == labels[:shift]).mean(),
                   (preds[shift:, j] == labels[shift:]).mean())
    return preds, labels, shift, accs


def run_on_stream(make_agg, preds, labels):
    agg = make_agg()
    rows = []
    for t in range(len(labels)):
        p = preds[t]
        y = labels[t]
        w = np.asarray(agg.weights, dtype=float)
        sig = float(np.sum(w * p))
        sys_pred = 1 if sig >= 0.5 else 0
        rows.append({"step": t, "weights": w, "correct": int(sys_pred == y),
                     "entropy": normalized_entropy(w)})
        agg.update_weights(list(p), y)
    return pd.DataFrame(rows)


def main():
    df = load()
    # Exploits -> Generic: Phase2에서 A_volume만 생존(~79%), B/C/D 모두 ~41%로 실패
    # → 다수결 기반 baseline까지 붕괴하는 '단일 생존자' 위험 시나리오
    R1, R2, T = "Exploits", "Generic", 1600
    seeds = list(range(30))

    models = {
        "DELTA (Proposed)":  lambda: DeltaAggregator(),
        "Fixed-Share Hedge": lambda: HedgeAggregator(eta=1.0, share=0.1),
        "Hedge/MW":          lambda: HedgeAggregator(eta=1.0),
        "Discounted Trust":  lambda: DiscountedTrustAggregator(0.98),
        "Bayesian BMA":      lambda: BayesianAggregator(),
        "Change-Point Reset":lambda: ChangePointResetAggregator(),
        "Simple Cumulative": lambda: SimpleCumulativeAggregator(),
        "Fixed LR-High":     lambda: FixedLRAggregator(0.50),
    }
    metric_keys = ("acc_P1", "acc_P2", "L_trans", "I_stat_detrended", "meanH")
    results = {m: {k: [] for k in metric_keys} for m in models}
    agent_acc_report = None

    for s in seeds:
        preds, labels, shift, accs = build_stream(df, R1, R2, T, s)
        if agent_acc_report is None:
            agent_acc_report = accs
        cfg = EnvConfig(n_agents=4, total_steps=len(labels),
                        regimes=[(0, [0] * 4), (shift, [0] * 4)])
        for m, mk in models.items():
            dfm = run_on_stream(mk, preds, labels)
            met = measure_metrics(dfm, cfg)
            for k in metric_keys:
                results[m][k].append(met[k])

    print(f"\n{'='*100}")
    print(f"X12  UNSW-NB15 실데이터: regime shift  benign+{R1}  ->  benign+{R2}  (T={T}, {len(seeds)} seeds)")
    print(f"{'='*100}")
    print("에이전트 view별 정확도 (Phase1 / Phase2):")
    for v in AGENT_NAMES:
        print(f"    {v:<12} P1={agent_acc_report[v][0]*100:5.1f}%   P2={agent_acc_report[v][1]*100:5.1f}%")
    print()
    header = f"{'Model':<22}" + "".join(f"{k:>20}" for k in metric_keys)
    print(header); print("-" * len(header))
    for m in models:
        cells = []
        for k in metric_keys:
            mean, ci = summarize(np.array(results[m][k], dtype=float))
            cells.append(f"{mean:8.2f}±{ci:<5.2f}")
        print(f"{m:<22}" + "".join(f"{c:>20}" for c in cells))
    print(f"\n[Wilcoxon vs DELTA] (acc_P2 / L_trans)")
    ref = "DELTA (Proposed)"
    for m in models:
        if m == ref:
            continue
        p_a = wilcoxon_vs(np.array(results[ref]["acc_P2"]), np.array(results[m]["acc_P2"]))
        p_l = wilcoxon_vs(np.array(results[ref]["L_trans"]), np.array(results[m]["L_trans"]))
        print(f"  {m:<22} acc_P2 p={p_a:.4g} | L_trans p={p_l:.4g}")


if __name__ == "__main__":
    main()
